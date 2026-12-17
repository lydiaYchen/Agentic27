"""Script the model only. The runner and its file checks execute in temporary directories."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys

import nbformat
import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import coding_agent as agent
import refactor
import workshop as lab
from session_memory import Book, Memory, plan, save
sys.path.pop(0)


@pytest.fixture
def scripted(monkeypatch, tmp_path):
    def generate(client, system, prompt, grammar, limit, *, retry=False):
        text = "A short note."
        if grammar.startswith('root ::= "'):
            text = json.loads(grammar.split(" ::= ")[1].split(" | ")[0])
        return dict(text=text, tokens=len(prompt.split()), finish="stop",
                    request=dict(messages=agent.messages(system, prompt), retry=retry))

    monkeypatch.setattr(agent, "generate", generate)
    monkeypatch.setattr(agent, "count_input", lambda client, system, prompt: len(prompt.split()))
    monkeypatch.setattr(lab, "serve", lambda *a: nullcontext(None))
    monkeypatch.setattr(lab, "weights", lambda: None)
    monkeypatch.setattr(lab, "metadata", lambda: {"scripted": True})
    monkeypatch.setattr(lab, "ROOT", tmp_path / "outputs")


@pytest.fixture
def demo(tmp_path):
    return refactor.interrupt(refactor.QUIET, tmp_path / "start")


def test_student_notebook():
    doc = nbformat.read(LAB / "lab.ipynb", as_version=4)
    nbformat.validate(doc)
    code = [cell for cell in doc.cells if cell.cell_type == "code"]
    assert len({c.id for c in doc.cells}) == len(doc.cells)
    assert sum("raise NotImplementedError" in c.source for c in code) == 5
    assert sum("lab.challenge(" in c.source for c in code) == 1
    for cell in code:
        assert not cell.outputs and cell.execution_count is None
        compile(cell.source, "lab.ipynb", "exec")


@pytest.mark.parametrize("task", [refactor.QUIET, refactor.JSON, refactor.ERRORS])
def test_real_interruption_and_complete_patch(tmp_path, task):
    pristine = refactor.snapshot(refactor.TEMPLATE)
    folder = tmp_path / "files"
    start = refactor.interrupt(task, folder)
    assert task.run_id not in agent.render(start.history)
    assert start.buffer == pristine["report.py"] and task.run_id in start.files["report.py"]
    assert "TypeError" in start.history[-1]["content"]
    assert task.flag in start.files["run_agent.py"]
    edits = {"Buffer": "Reopen report.py", "Events": "Log every event", "Trace": "Save trace",
             "Display": "Show errors" if task.errors else "Hide all events", "Answer": task.final}
    diff = refactor.patch(folder, start, edits)
    assert "recorder.py" in diff and "report.py" in diff
    assert refactor.check(folder, task)["hits"] == len(refactor.CHECKS)
    assert refactor.snapshot(refactor.TEMPLATE) == pristine


@pytest.mark.parametrize("key,choice,failed", [
    ("Buffer", "Use cached buffer", "My edit"),
    ("Answer", "JSON", "Terminal"),
    ("Display", "Show errors", "Terminal"),
    ("Events", "Skip event log", "Events"),
    ("Trace", "Skip trace", "Trace"),
])
def test_independent_failures(scripted, demo, tmp_path, monkeypatch, key, choice, failed):
    ask = agent.ask

    def override(*args, **kwargs):
        result = ask(*args, **kwargs)
        if choice in args[3]:
            result["text"] = choice
        return result

    monkeypatch.setattr(agent, "ask", override)
    row = agent.run(None, tmp_path / "attempt", demo, "full")
    assert row["edits"][key] == choice
    assert [k for k, ok in row["tests"].items() if not ok] == [failed]
    assert row["hits"] == 4
    assert refactor.snapshot(tmp_path / "start") == demo.files


def test_normal_output_regression(scripted, demo, tmp_path):
    folder = tmp_path / "patch"
    agent.run(None, folder, demo, "full")
    report = folder / "report.py"
    report.write_text(report.read_text().replace("Answer:", "Result:"))
    tests = refactor.check(folder, demo.task)["tests"]
    assert not tests["Normal"] and tests["Terminal"]


def test_preflight_stops_before_inference(scripted, demo, tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "generate", lambda *a, **kw: pytest.fail("unexpected generation"))
    row = agent.run(None, tmp_path / "small", demo, "raw", window=1)
    assert row["blocked"]["stage"] == "Buffer" and not row["calls"]
    assert not row["tests"] and not row["diff"] and row["total"] == 0
    assert refactor.snapshot(tmp_path / "small") == demo.files


def test_exact_window_and_count_drift(scripted, demo, monkeypatch):
    s = agent.Session(None, demo, None, "", 4)
    assert s.call("test", "one two", ["Yes"], 2) == "Yes"
    monkeypatch.setattr(agent, "count_input", lambda *a: 1)
    with pytest.raises(RuntimeError, match="count differs"):
        s.call("test", "one two", ["Yes"], 2)


def test_mask_detects_mutation_and_missing_user(demo):
    def mutate(history, keep):
        if history:
            history[0]["content"] = "changed"
        return history

    with pytest.raises(ValueError, match="unchanged"):
        lab.check_mask(mutate, demo)
    with pytest.raises(ValueError, match="one message"):
        lab.check_mask(lambda h, k: [m for m in h if m["role"] == "tool"], demo)
    with pytest.raises(ValueError, match="keep=0"):
        lab.check_mask(lambda h, k: h.copy(), demo)
    assert demo.history[0]["content"] == demo.task.request


@pytest.mark.parametrize("bad", [
    lambda h, s: h,
    lambda h, s: [s(h, "Everything.")],
    lambda h, s: [s(h[:1], ""), *h[-3:]],
    lambda h, s: [s(h[:1], "Brief."), s(h[:1], "Again.")],
    lambda h, s: [s(h[:1], "Brief."), *h[-2:]],
    lambda h, s: [s(h[:2][::-1], "Reversed."), *h[-3:]],
])
def test_handoff_rejects_lost_steering_and_invalid_selections(scripted, demo, bad):
    with pytest.raises(ValueError):
        lab.check_handoff(bad, demo)


def fixed_handoff(history, summarize):
    # A fixture for the known ten-message transcript, not a general policy.
    assert len(history) == 10
    return [summarize(history[:1], "Summarize.")] + history[7:]


def test_handoff_window_applies_to_summary(scripted, demo, tmp_path):
    row = agent.run(None, tmp_path / "blocked", demo, "handoff", fixed_handoff, window=65)
    assert row["blocked"]["stage"] == "compact" and not row["calls"]


def test_summary_and_comparison_are_logged(scripted, demo, tmp_path):
    row = agent.run(None, tmp_path / "patch", demo, "handoff", fixed_handoff)
    assert [c["stage"] for c in row["calls"]] == ["compact", "Buffer", "Events", "Trace", "Display", "Answer"]
    assert row["kept"][1:] == demo.history[7:] and row["trace"] == demo.history
    assert row["total"] == sum(c["tokens"] for c in row["calls"])
    assert row["peak"] == max(c["tokens"] for c in row["calls"])
    assert all(c["required"] <= row["window"] for c in row["calls"])
    assert json.loads((tmp_path / "patch/run.json").read_text()) == row
    lab.inspect_history(row)
    lab.inspect_call(row, -1)


def test_reflection_control_and_isolation(scripted, demo, tmp_path):
    first = agent.run(None, tmp_path / "first", demo, "handoff", fixed_handoff)
    assert first["correct"]
    attempt = lab.review(demo, first)
    assert not attempt["tests"]["Events"] and first["tests"]["Events"]
    note, rows = lab.retry(demo, first, attempt, lambda a, w: w(a["update"], "Diagnose."))
    assert rows["fresh"]["kept"] == first["kept"]
    assert rows["feedback"]["kept"][-1]["content"] == lab.raw_feedback(attempt)
    assert rows["reflection"]["kept"][-1]["content"] == note
    for row in rows.values():
        assert row["kept"][:len(first["kept"])] == first["kept"]
        assert row["calls"][0]["request"]["retry"]
        assert row["diff"] == first["diff"]
    assert len({r["folder"] for r in rows.values()}) == 3


@pytest.mark.parametrize("bad", [
    lambda a, w: None,
    lambda a, w: "Pretend output",
    lambda a, w: w("", "Explain"),
    lambda a, w: w("x" * 1000, "Explain"),
    lambda a, w: w("One", "Explain") + w("Two", "Explain"),
])
def test_invalid_reflection(bad):
    with pytest.raises(ValueError):
        lab.preview({}, bad)


def preset(items, book):
    # Supply the final file contents directly to test the archive in isolation.
    (book.path / "USER.md").write_text(f"Editing: {items[2].note}")
    (book.path / "MEMORY.md").write_text(f"Trace: {items[3].note}")


@pytest.fixture
def profile(tmp_path):
    return save(tmp_path / "profile", {"output": "one run"}, "A note.", preset)


def test_frozen_snapshots_and_archive(profile):
    before = profile.snapshot()
    profile.put("USER", "Extra", "First")
    profile.put("USER", "Extra", "Second")
    after = profile.snapshot()
    profile.remove("USER", "Extra")
    assert profile.snapshot() == before and before != after
    assert "Extra: Second" in after.user and "First" not in after.user
    assert [m.key for m in profile.search("events")] == ["Events", "Events", "Website"]
    assert [m.revision for m in profile.search("TRACE")] == [1, 2, 5]
    assert "one run" in (profile.path / "sessions.json").read_text()
    assert "one run" not in before.render()


@pytest.mark.parametrize("section,key,text", [
    ("OTHER", "Key", "value"), ("USER", "Key: a", "value"),
    ("MEMORY", "two\nlines", "value"), ("USER", "Key", "a\nb"), ("USER", "Key", ""),
])
def test_invalid_entries(tmp_path, section, key, text):
    with pytest.raises(ValueError):
        Book(tmp_path).put(section, key, text)


def test_rejects_stale_storage_and_oversize_prompt(tmp_path, profile):
    with pytest.raises(ValueError, match="editing preference"):
        save(tmp_path / "old", {}, "", lambda *a: None)
    with pytest.raises(ValueError, match="matching"):
        plan(profile, lambda *a: Memory("Other", "fake", "invented"))
    with pytest.raises(ValueError, match="at most one"):
        plan(profile, lambda area, snap, search: search(area)[0])
    profile.put("MEMORY", "Long", "x" * 250)
    with pytest.raises(ValueError, match="characters"):
        plan(profile, lambda *a: None)


@pytest.mark.parametrize("bad", [
    lambda area, snap, search: None,
    lambda area, snap, search: search(area)[0],
    lambda area, snap, search: max(search(area), key=lambda m: m.revision),
    lambda area, snap, search: next((m for m in search(area) if m.key == area), None),
])
def test_recall_rejects_unrelated_and_outdated_items(bad):
    with pytest.raises(ValueError):
        lab.check_recall(bad)


def test_transfer_resets_history(scripted, profile):
    runs = lab.transfer(fixed_handoff, profile, lambda *a: None)
    assert runs["none"]["trace"] == runs["memory"]["trace"]
    assert "ci-17" not in runs["memory"]["history"]
    assert not runs["none"]["memory"]
    assert runs["memory"]["memory"] == profile.snapshot().render()


def test_challenge_records_actual_last_patch_and_reopens(scripted, profile, tmp_path):
    out = tmp_path / "round"
    rows = lab.challenge(fixed_handoff, lambda a, w: w(a["update"], "Review."), profile,
                         lambda *a: None, out)
    assert list(rows) == ["first", "retry"]
    assert rows["first"]["memory"] == rows["retry"]["memory"]
    assert rows["retry"]["kept"][-1]["role"] == "reflection"
    assert rows["retry"]["hits"] == json.loads((out / "score.json").read_text())["score"]
    assert lab.challenge(None, None, None, None, out) == rows


def test_overflow_does_not_lock_round(scripted, profile, tmp_path, monkeypatch):
    out = tmp_path / "round"
    monkeypatch.setattr(agent, "count_input", lambda *a: 1000)
    rows = lab.challenge(fixed_handoff, None, profile, lambda *a: None, out)
    assert rows["first"]["blocked"]["stage"] == "compact"
    assert not (out / "score.json").exists()
