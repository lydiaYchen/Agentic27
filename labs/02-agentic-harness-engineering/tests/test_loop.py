import copy
import json
import time
import pytest


def call(command="pwd", name="shell", id="a", arguments=None):
    return {"id": id, "type": "function", "function": {
        "name": name, "arguments": json.dumps({"command": command}) if arguments is None else arguments}}


def assistant(*calls, content=None):
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


def test_shell_outputs_and_files(support, tmp_path):
    result = support.run_shell("printf saved > artifact.txt; printf out; printf err >&2; exit 3", tmp_path)
    assert result["returncode"] == 3
    assert result["stdout"] == "out" and result["stderr"] == "err"
    assert (tmp_path / "artifact.txt").read_text() == "saved"


def test_shell_timeout_and_clip(support, tmp_path):
    start = time.monotonic()
    result = support.run_shell("sleep 10", tmp_path, timeout=0.1)
    assert result["timed_out"] and result["returncode"] != 0
    assert time.monotonic() - start < 5
    result = support.run_shell("printf abcdef", tmp_path, max_chars=3)
    assert result["stdout"] == "abc" and result["truncated"]


def test_execute_call(exercises, tmp_path):
    result = exercises["execute_call"](call("printf ok"), tmp_path)
    assert result["stdout"] == "ok"


@pytest.mark.parametrize("bad", [call(name="python"), call(arguments="{"),
                                    call(arguments='{"command": 1}'),
                                    call(arguments='{"command": "pwd", "extra": 1}')])
def test_invalid_call_never_executes(exercises, tmp_path, bad, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Invalid tool call executed")
    monkeypatch.setitem(exercises, "run_shell", fail)
    assert "error" in exercises["execute_with_feedback"](bad, tmp_path)


def test_agent_loop_multiple_calls_then_answer(exercises, tmp_path):
    replies = iter([(assistant(call(id="a"), call(id="b"), content="I will check"), "tool_calls"),
                    (assistant(content="done"), "stop")])
    histories = []
    def ask(messages):
        histories.append(copy.deepcopy(messages))
        return next(replies)
    result = exercises["agent_loop"]("test", ask, lambda c, w: {"seen": c["id"]}, tmp_path)
    assert result["answer"] == "done"
    assert [m["role"] for m in result["messages"]] == [
        "system", "user", "assistant", "tool", "tool", "assistant"]
    assert [m["tool_call_id"] for m in histories[1][-2:]] == ["a", "b"]
    assert json.loads(histories[1][-1]["content"]) == {"seen": "b"}


def test_agent_loop_no_tool_finishes_without_execution(exercises, tmp_path):
    def fail(*args):
        pytest.fail("Executed when there was no call")
    result = exercises["agent_loop"]("hello", lambda _: (assistant(content="Hello"), "stop"), fail, tmp_path)
    assert result["answer"] == "Hello"


def test_step_limit(exercises, tmp_path):
    result = exercises["agent_loop"]("test", lambda _: (assistant(call()), "tool_calls"),
                                         lambda c, w: {}, tmp_path, max_steps=3)
    assert result["status"] == "step_limit"
    assert result["answer"] is None and result["model_calls"] == 3
    assert len([m for m in result["messages"] if m["role"] == "tool"]) == 3


@pytest.mark.parametrize("reason,status", [("length", "truncated"), ("content_filter", "unexpected_finish")])
def test_incomplete_is_not_success(exercises, tmp_path, reason, status):
    message = assistant(call()) if reason == "length" else assistant(content="partial")
    def fail(*args):
        pytest.fail("Executed an incomplete response")
    result = exercises["agent_loop"]("test", lambda _: (message, reason), fail, tmp_path)
    assert result["status"] == status and result["answer"] is None
    assert result["model_calls"] == 1


def test_error_is_observed_before_next_decision(exercises, tmp_path):
    replies = iter([(assistant(call(arguments="{")), "tool_calls"),
                    (assistant(call("printf recovered", id="b")), "tool_calls"),
                    (assistant(content="finished"), "stop")])
    histories = []
    def ask(messages):
        histories.append(copy.deepcopy(messages))
        return next(replies)
    result = exercises["agent_loop"]("test", ask, exercises["execute_with_feedback"], tmp_path)
    assert result["status"] == "finished"
    assert "error" in json.loads(histories[1][-1]["content"])
    assert json.loads(histories[2][-1]["content"])["stdout"] == "recovered"


def test_api_error_is_not_retried(exercises, tmp_path):
    requests = []
    def fail(messages):
        requests.append(1)
        raise ConnectionError("offline")
    with pytest.raises(ConnectionError):
        exercises["agent_loop"]("test", fail, None, tmp_path)
    assert len(requests) == 1


def test_agent_loop_last_request_can_answer_with_no_call_field(exercises, tmp_path):
    replies = iter([
        (assistant(call(id="first"), call(id="second"), content="Checking"), "tool_calls"),
        ({"role": "assistant", "content": "done"}, "stop"),
    ])
    seen = []
    result = exercises["agent_loop"](
        "look twice", lambda _: next(replies),
        lambda c, w: seen.append(c["id"]) or {"ok": True}, tmp_path, max_steps=2,
    )
    assert seen == ["first", "second"]
    assert (result["status"], result["model_calls"], result["answer"]) == ("finished", 2, "done")
    assert [m["role"] for m in result["messages"]] == [
        "system", "user", "assistant", "tool", "tool", "assistant"
    ]


def test_step_limit_after_two_calls_in_one_reply(exercises, tmp_path):
    message = assistant(call(id="one"), call(id="two"))
    result = exercises["agent_loop"](
        "test", lambda _: (message, "tool_calls"), lambda c, w: {"id": c["id"]},
        tmp_path, max_steps=1,
    )
    assert result["status"] == "step_limit" and result["model_calls"] == 1
    assert [m["tool_call_id"] for m in result["messages"] if m["role"] == "tool"] == ["one", "two"]


def test_agent_loop_saves_truncated_reply_without_acting(exercises, tmp_path):
    final = assistant(call(id="never"))
    replies = iter([(assistant(call(id="first")), "tool_calls"), (final, "length")])
    seen = []
    result = exercises["agent_loop"](
        "test", lambda _: next(replies),
        lambda c, w: seen.append(c["id"]) or {"ok": True}, tmp_path,
    )
    assert result["messages"][-1] == final and result["answer"] is None
    assert result["status"] == "truncated" and result["model_calls"] == 2
    assert seen == ["first"]


def test_agent_loop_empty_final_content(exercises, tmp_path):
    final = {"role": "assistant", "content": None, "tool_calls": None}
    result = exercises["agent_loop"](
        "test", lambda _: (final, "stop"), lambda *_: pytest.fail("Unexpected call"), tmp_path,
    )
    assert result["answer"] == "" and result["status"] == "finished"
