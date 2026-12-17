import copy
import json
import pytest


def execute_file_call(exercises, call, workspace, registry):
    return exercises["execute_with_feedback"](
        call, workspace, lambda c, w: exercises["execute_call"](c, w, registry=registry))


def call(name, args, id="a"):
    return {"id": id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(args)}}


def proposed(*calls):
    return {"role": "assistant", "tool_calls": list(calls)}, "tool_calls"


@pytest.fixture
def registry(exercises, support):
    return {schema["function"]["name"]: {
        "schema": schema, "function": exercises[schema["function"]["name"]]
    } for schema in support.FILE_TOOLS}


def test_file_tools(exercises, tmp_path):
    text = "first\nsecond\nlast"
    (tmp_path / "directory").mkdir()
    result = exercises["write_file"](tmp_path, "note.txt", text)
    assert result == {"path": "note.txt", "characters_written": len(text)}
    assert exercises["list_files"](tmp_path) == {"entries": [
        {"name": "directory", "kind": "directory"}, {"name": "note.txt", "kind": "file"}]}
    assert exercises["read_file"](tmp_path, "note.txt") == {"content": text, "truncated": False}
    exercises["write_file"](tmp_path, "note.txt", "")
    assert exercises["read_file"](tmp_path, "note.txt") == {"content": "", "truncated": False}
    exercises["write_file"](tmp_path, "note.txt", "a" * 4001)
    clipped = exercises["read_file"](tmp_path, "note.txt")
    assert clipped == {"content": "a" * 4000, "truncated": True}


@pytest.mark.parametrize("name,args", [
    ("read_file", {"path": "../secret.txt"}),
    ("write_file", {"path": "../secret.txt", "content": "changed"}),
    ("list_files", {"path": ".."}),
])
def test_paths_cannot_leave_workspace(exercises, registry, tmp_path, name, args):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("untouched")
    result = execute_file_call(exercises, call(name, args), workspace, registry)
    assert "error" in result
    assert secret.read_text() == "untouched"


def test_symlink_and_absolute_path_rejected(exercises, registry, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    (workspace / "link.txt").symlink_to(outside)
    for path in ("link.txt", str(outside)):
        assert "error" in execute_file_call(exercises,
            call("read_file", {"path": path}), workspace, registry)


@pytest.mark.parametrize("name,args", [
    ("shell", {"command": "pwd"}),
    ("read_file", {"path": "missing.txt"}),
    ("read_file", {"path": "note.txt", "start_line": 0}),
    ("read_file", {"path": "note.txt", "max_lines": 101}),
    ("write_file", {"path": "note.txt", "content": "text", "extra": True}),
    ("write_file", {"path": "missing/note.txt", "content": "text"}),
])
def test_registry_errors_are_observations(exercises, registry, tmp_path, name, args):
    assert "error" in execute_file_call(exercises, call(name, args), tmp_path, registry)
    assert not (tmp_path / "note.txt").exists()


def test_registry_invokes_only_validated_function(exercises, registry, tmp_path):
    seen = []
    registry["write_file"]["function"] = lambda workspace, **args: seen.append(args) or {"ok": True}
    result = execute_file_call(exercises,
        call("write_file", {"path": "note.txt", "content": 5}), tmp_path, registry)
    assert "error" in result and seen == []
    result = execute_file_call(exercises,
        call("write_file", {"path": "note.txt", "content": "hi"}), tmp_path, registry)
    assert result == {"ok": True} and seen == [{"path": "note.txt", "content": "hi"}]


def test_steering_cancels_entire_batch_before_correction(exercises, registry, tmp_path):
    replies = iter([
        proposed(call("write_file", {"path": "old.txt", "content": "old"}, "a"),
                 call("write_file", {"path": "other.txt", "content": "old"}, "b")),
        proposed(call("write_file", {"path": "new.txt", "content": "new"}, "c")),
        ({"role": "assistant", "content": "Done"}, "stop"),
    ])
    histories = []
    def ask(messages):
        histories.append(copy.deepcopy(messages))
        return next(replies)
    directions = iter(["Use new.txt instead", ""])
    result = exercises["agent_loop"](
        "Write old.txt", ask,
        lambda c, w: execute_file_call(exercises, c, w, registry),
        tmp_path, steer_fn=lambda m: next(directions))
    assert result["status"] == "finished" and result["model_calls"] == 3
    assert not (tmp_path / "old.txt").exists() and not (tmp_path / "other.txt").exists()
    assert (tmp_path / "new.txt").read_text() == "new"
    assert [m["role"] for m in histories[1]] == ["system", "user", "assistant", "tool", "tool", "user"]
    for message, id in zip(histories[1][3:5], ["a", "b"]):
        assert message["tool_call_id"] == id
        assert json.loads(message["content"]) == {"cancelled": True, "reason": "User redirected the task"}
    assert histories[1][-1]["content"] == "Use new.txt instead"


def test_stop_preserves_prior_effects_and_cancels_pending(exercises, registry, tmp_path):
    replies = iter([
        proposed(call("write_file", {"path": "prior.txt", "content": "keep"}, "a")),
        proposed(call("write_file", {"path": "pending.txt", "content": "cancel"}, "b")),
    ])
    directions = iter(["", "/stop"])
    result = exercises["agent_loop"]("test", lambda _: next(replies),
        lambda c, w: execute_file_call(exercises, c, w, registry),
        tmp_path, steer_fn=lambda m: next(directions))
    assert result["status"] == "stopped_by_user" and result["answer"] is None
    assert result["model_calls"] == 2
    assert (tmp_path / "prior.txt").read_text() == "keep"
    assert not (tmp_path / "pending.txt").exists()
    assert json.loads(result["messages"][-1]["content"]) == {
        "cancelled": True, "reason": "User stopped the run"}


@pytest.mark.parametrize("reason,status", [("length", "truncated"), ("stop", "finished"),
                                            ("content_filter", "unexpected_finish")])
def test_steering_skips_incomplete_and_final_responses(exercises, tmp_path, reason, status):
    def fail(*args):
        pytest.fail("Should not prompt or execute")
    message = proposed(call("list_files", {}))[0] if reason == "length" else {
        "role": "assistant", "content": "answer"}
    result = exercises["agent_loop"]("test", lambda _: (message, reason), fail, tmp_path, steer_fn=fail)
    assert result["status"] == status
    assert result["answer"] == ("answer" if status == "finished" else None)


def test_steering_still_consumes_step_budget(exercises, tmp_path):
    def fail(*args):
        pytest.fail("Cancelled call executed")
    result = exercises["agent_loop"]("test", lambda _: proposed(call("list_files", {})),
        fail, tmp_path, steer_fn=lambda m: "Try a different action", max_steps=2)
    assert result["status"] == "step_limit" and result["model_calls"] == 2
    assert result["answer"] is None
    assert len([m for m in result["messages"] if m["role"] == "tool"]) == 2


def test_steering_reviews_once_per_batch_and_strips_whitespace(exercises, tmp_path):
    first = proposed(call("list_files", {}, "a"), call("list_files", {}, "b"))
    second = proposed(call("list_files", {}, "c"))
    replies = iter([first, second])
    inputs = iter(["  ", " /stop  "])
    history = []

    def review(message):
        history.append(("review", message))
        return next(inputs)

    def run(request, workspace):
        history.append(("execute", request["id"]))
        return {"ok": True}

    result = exercises["agent_loop"](
        "test", lambda _: next(replies), run, tmp_path, steer_fn=review,
    )
    assert history == [("review", first[0]), ("execute", "a"), ("execute", "b"), ("review", second[0])]
    assert result["status"] == "stopped_by_user" and result["model_calls"] == 2
