"""Exercise the terminal runner through the real SDK with scripted HTTP responses."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import httpx
from openai import OpenAI
import pytest

LAB = Path(__file__).resolve().parents[1]


def tool(name, args, id="a"):
    return {"id": id, "type": "function", "function": {
        "name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def runner(support, exercises, monkeypatch):
    monkeypatch.setitem(sys.modules, "lab_support", support)
    spec = importlib.util.spec_from_file_location("lab2_runner", LAB / "run_agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_exercises", lambda _: SimpleNamespace(**exercises))
    return module


def backend(runner, monkeypatch, replies):
    replies = iter(replies)
    requests = []
    def respond(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [
                {"id": "lab2-lfm3", "object": "model", "created": 0, "owned_by": "local"}]})
        requests.append(json.loads(request.content))
        message, reason = next(replies)
        return httpx.Response(200, json={
            "id": "scripted", "object": "chat.completion", "created": 0, "model": "lab2-lfm3",
            "choices": [{"index": 0, "message": message, "finish_reason": reason}]})
    def client(**kwargs):
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(runner, "OpenAI", client)
    return requests


def read_run(tmp_path):
    path, = tmp_path.glob("task-*/trace.json")
    return path.parent, json.loads(path.read_text())


@pytest.mark.parametrize("tools,name,args", [
    ("shell", "shell", {"command": "cat notes.txt"}),
    ("files", "read_file", {"path": "notes.txt"}),
])
def test_runner_tools(runner, monkeypatch, tmp_path, tools, name, args):
    requests = backend(runner, monkeypatch, [
        ({"role": "assistant", "tool_calls": [tool(name, args)]}, "tool_calls"),
        ({"role": "assistant", "content": "CEDAR-42"}, "stop"),
    ])
    assert runner.main(["--tools", tools, "--task-id", "find", "--output-dir", str(tmp_path)]) == 0
    workspace, run = read_run(tmp_path)
    assert run["status"] == "finished" and run["answer"] == "CEDAR-42"
    assert requests[0]["model"] == "lab2-lfm3"
    assert "CEDAR-42" in requests[1]["messages"][-1]["content"]
    names = [t["function"]["name"] for t in requests[0]["tools"]]
    assert names == (["shell"] if tools == "shell" else ["list_files", "read_file", "write_file"])
    assert (workspace / "events.jsonl").exists()


def test_runner_web_tools(runner, monkeypatch, tmp_path):
    requests = backend(runner, monkeypatch, [
        ({"role": "assistant", "tool_calls": [tool("fetch_page", {"url": "ftp://example.org"})]}, "tool_calls"),
        ({"role": "assistant", "content": "Could not open it"}, "stop"),
    ])
    assert runner.main(["--tools", "web", "--task-id", "web", "--output-dir", str(tmp_path)]) == 0
    names = [t["function"]["name"] for t in requests[0]["tools"]]
    assert names == ["list_files", "read_file", "write_file", "web_search", "fetch_page"]
    assert "error" in json.loads(requests[1]["messages"][-1]["content"])


def test_smoke_never_executes(runner, monkeypatch, tmp_path):
    backend(runner, monkeypatch, [
        ({"role": "assistant", "tool_calls": [tool("shell", {"command": "touch forbidden.txt"})]}, "tool_calls")])
    assert runner.main(["--smoke-test", "--output-dir", str(tmp_path)]) == 0
    workspace, run = read_run(tmp_path)
    assert run["status"] == "smoke_passed"
    assert not (workspace / "forbidden.txt").exists()


def test_one_step_leaves_second_batch_unexecuted(runner, monkeypatch, tmp_path):
    backend(runner, monkeypatch, [
        ({"role": "assistant", "tool_calls": [tool("shell", {"command": "pwd"})]}, "tool_calls"),
        ({"role": "assistant", "tool_calls": [tool("shell", {"command": "touch forbidden.txt"}, "b")]}, "tool_calls"),
    ])
    runner.main(["--one-step", "--task", "Run pwd", "--output-dir", str(tmp_path)])
    workspace, run = read_run(tmp_path)
    assert run["status"] == "one_step" and run["model_calls"] == 2
    assert not (workspace / "forbidden.txt").exists()


@pytest.mark.parametrize("tools", ["shell", "files"])
def test_terminal_steering_records_cancellation(runner, monkeypatch, tmp_path, tools):
    def write_call(path, id="a"):
        if tools == "shell":
            return tool("shell", {"command": f"printf hi > {path}"}, id)
        return tool("write_file", {"path": path, "content": "hi"}, id)
    requests = backend(runner, monkeypatch, [
        ({"role": "assistant", "tool_calls": [write_call("old.txt")]}, "tool_calls"),
        ({"role": "assistant", "tool_calls": [write_call("new.txt", "b")]}, "tool_calls"),
        ({"role": "assistant", "content": "Wrote new.txt"}, "stop"),
    ])
    directions = iter(["Use new.txt", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(directions))
    runner.main(["--tools", tools, "--steer", "--task-id", "copy", "--output-dir", str(tmp_path)])
    workspace, run = read_run(tmp_path)
    assert run["status"] == "finished"
    assert run["config"]["tool_interface"] == tools
    assert run["config"]["steering"] is True
    assert not (workspace / "old.txt").exists()
    assert (workspace / "new.txt").read_text() == "hi"
    assert requests[1]["messages"][-1] == {"role": "user", "content": "Use new.txt"}
    assert json.loads(requests[1]["messages"][-2]["content"])["cancelled"]


def test_failed_request_leaves_event_log(runner, monkeypatch, tmp_path):
    backend(runner, monkeypatch, [])
    with pytest.raises(Exception):
        runner.main(["--task-id", "find", "--output-dir", str(tmp_path)])
    log, = tmp_path.glob("task-*/events.jsonl")
    assert json.loads(log.read_text().splitlines()[-1])["kind"] == "error"


@pytest.mark.parametrize("tools", ["shell", "files"])
def test_custom_workspace_preserves_inputs_and_saves_trace_separately(runner, monkeypatch, tmp_path, tools):
    practice = tmp_path / "practice"
    practice.mkdir()
    (practice / "notes.txt").write_text("My own notes")
    output = tmp_path / "runs"
    proposed = (tool("shell", {"command": "cat notes.txt"}) if tools == "shell"
                else tool("read_file", {"path": "notes.txt"}))
    requests = backend(runner, monkeypatch, [
        ({"role": "assistant", "tool_calls": [proposed]}, "tool_calls"),
        ({"role": "assistant", "content": "My own notes"}, "stop"),
    ])
    runner.main(["--workspace", str(practice), "--tools", tools,
                 "--task", "Read notes.txt", "--output-dir", str(output)])
    trace, = output.glob("run-*/trace.json")
    run = json.loads(trace.read_text())
    assert run["status"] == "finished"
    assert run["config"]["workspace"] == str(practice)
    assert "My own notes" in requests[1]["messages"][-1]["content"]
    assert [p.name for p in practice.iterdir()] == ["notes.txt"]
    assert (practice / "notes.txt").read_text() == "My own notes"


def test_nonexistent_workspace_is_rejected_before_requests(runner, tmp_path):
    with pytest.raises(SystemExit) as error:
        runner.main(["--workspace", str(tmp_path / "absent"), "--task", "List files"])
    assert error.value.code == 2
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("number,inputs,answer", [
    (1, {"releases.txt"}, "PINE-73"),
    (2, {"rooms.csv"}, "Cedar"),
    (3, {"settings.txt"}, "host=localhost\nport=8080\ntimeout=30\nretries=2"),
    (4, {"roster.txt", "checkins.txt"}, "Ava\nZoe"),
    (5, {"orders.csv", "prices.csv"}, "22"),
])
def test_challenge(runner, monkeypatch, tmp_path, capsys, number, inputs, answer):
    write = tool("write_file", {"path": "answer.txt", "content": answer})
    requests = backend(runner, monkeypatch, [
        ({"role": "assistant", "tool_calls": [write]}, "tool_calls"),
        ({"role": "assistant", "content": "Done"}, "stop"),
    ])
    runner.main(["--challenge", str(number), "--output-dir", str(tmp_path)])
    workspace, run = read_run(tmp_path)
    assert {p.name for p in workspace.iterdir()} == inputs | {"trace.json", "events.jsonl", "answer.txt"}
    for name in inputs:
        assert (workspace / name).read_text() == runner.CHALLENGES[number][1][name]
    assert run["config"]["tool_interface"] == "files"
    assert run["config"]["steering"] is False
    assert run["config"]["max_steps"] == 8
    assert requests[0]["messages"][-1]["content"] == runner.CHALLENGES[number][0]
    assert answer not in str(requests[0])
    assert (workspace / "answer.txt").read_text() == answer
    assert f"answer.txt: {answer}" in capsys.readouterr().out


def test_challenge_retry_starts_fresh(runner, monkeypatch, tmp_path, capsys):
    backend(runner, monkeypatch, [({"role": "assistant", "content": "Done"}, "stop")] * 2)
    args = ["--challenge", "1", "--output-dir", str(tmp_path)]
    runner.main(args)
    original, _ = read_run(tmp_path)
    (original / "answer.txt").write_text("previous")
    capsys.readouterr()
    runner.main(args)
    retry, = set(tmp_path.iterdir()) - {original}
    assert not (retry / "answer.txt").exists()
    assert "answer.txt: (missing)" in capsys.readouterr().out
    assert (original / "answer.txt").read_text() == "previous"


@pytest.mark.parametrize("options", [["--steer"], ["--workspace", "."], ["--tools", "shell"]])
def test_challenge_rejects_conflicts(runner, options, tmp_path):
    with pytest.raises(SystemExit) as error:
        runner.main(["--challenge", "1", "--output-dir", str(tmp_path), *options])
    assert error.value.code == 2
    assert list(tmp_path.iterdir()) == []
