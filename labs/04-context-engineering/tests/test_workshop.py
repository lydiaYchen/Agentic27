"""Scripted tests. No llama server, model download or completed student copy required."""

from contextlib import nullcontext
import json
import sys
from pathlib import Path

import nbformat
import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import coding_agent
import workshop as lab
from queues import PROJECTS, cases
from session_memory import Book, Example, Memory, plan, save
sys.path.pop(0)


@pytest.fixture
def scripted(monkeypatch):
    """Choose the first visible option or continue. Never consult the answer key."""
    def ask(client, system, prompt, labels, limit):
        answer = "CONTINUE" if "CONTINUE" in labels else next(iter(labels))
        return dict(text=answer, tokens=len(prompt.split()), choices=list(labels),
                    request={"messages": [{"content": system}, {"content": prompt}]})

    monkeypatch.setattr(coding_agent, "ask", ask)
    monkeypatch.setattr(coding_agent, "generate", lambda *a: dict(text="Sample instruction."))
    monkeypatch.setattr(lab, "serve", lambda *a: nullcontext(None))
    monkeypatch.setattr(lab, "weights", lambda: None)
    monkeypatch.setattr(lab, "metadata", lambda: {"scripted": True})


@pytest.fixture
def reviews():
    return tuple(Example(key, f"Usual {key} viewer", "trace", False, "feedback") for key in PROJECTS)


@pytest.fixture
def notes():
    return tuple(Memory(key, "raw evidence", f"Sample note {key}.") for key in PROJECTS)


def sample_book(items, book):
    # Fixtures represent the files after editing, independently of the exercise.
    (book.path / "USER.md").write_text(
        f"Issues: {items[0].note}\nBuilds: {items[1].note}", encoding="utf-8")
    (book.path / "MEMORY.md").write_text(
        "Corrections: A maintainer correction overrides the original issue.", encoding="utf-8")


def test_review_and_new_projects_use_same_preference():
    seen = set()
    preferences = []
    for final in (False, True):
        current = []
        for review, task in zip(cases(final, True), cases(final), strict=True):
            assert review.project == task.project
            assert review.sort == task.sort
            current.append(task.sort)
            for t in (review, task):
                ids = {r["id"] for r in t.data()}
                assert ids.isdisjoint(seen)
                seen.update(ids)
            approved = [line.split()[0] for line in review.feedback().splitlines()[3:]]
            key = ("name", "priority", "created")[review.sort]
            expected = sorted(review.data(), key=lambda row: row[key], reverse=review.sort != 0)
            assert approved == [row["name"] for row in expected]
        assert sorted(current) == [0, 1, 2]
        preferences.append(current)
    assert all(a != b for a, b in zip(*preferences, strict=True))


@pytest.mark.parametrize("final", [False, True])
def test_real_patches_and_independent_tests(tmp_path, final):
    for t in cases(final):
        folder = tmp_path / t.project
        t.create(folder)
        assert t.grade(folder)["hits"] == 0
        observations = t.observe(folder)
        assert len(observations) == 5
        assert t.states[t.target] in observations[0]
        assert str(t.data()[0]) in observations[1]
        assert str(t.data(test=True)[0]) not in observations[1]
        changes = dict(include=t.edits["include"][t.target], order=t.edits["order"][t.sort],
                       display=t.edits["display"][t.field])
        with pytest.raises(ValueError, match="Unknown"):
            t.patch(folder, dict(changes, order="unlisted()"))
        diff = t.patch(folder, changes)
        assert all(f"+    return {c}" in diff for c in changes.values())
        assert t.grade(folder)["correct"]
        # A bad display must not cost either of the other points.
        (folder / "inbox.py").write_text((folder / "inbox.py").read_text().replace(
            "return " + changes["display"], "return None"))
        result = t.grade(folder)
        assert result["hits"] == 2
        assert result["tests"] == dict(include=True, order=True, display=False)


def test_compaction_drops_rows_and_counts_every_call(tmp_path, scripted):
    task = next(cases())
    row = coding_agent.run(None, tmp_path / "a", task, policy=lambda i, *args: i == 2)
    assert [e["after"] for e in row["events"] if e["compact"]] == [2]
    assert len(row["events"][1]["kept"].splitlines()) == 2
    lost = str(task.data()[0])
    assert lost in row["events"][1]["before"]
    for call in row["calls"]:
        if call["stage"] in task.edits:
            assert lost not in call["request"]["messages"][-1]["content"]
    assert row["peak"] == max(c["tokens"] for c in row["calls"])
    assert row["total"] == sum(c["tokens"] for c in row["calls"])
    assert row["hits"] == task.grade(tmp_path / "a")["hits"]


def test_forced_checkpoint_preserves_source(tmp_path, scripted):
    task = next(cases())
    row = coding_agent.run(None, tmp_path / "b", task, policy=lambda *a: False, limited=True)
    assert [e["forced"] for e in row["events"]] == [False, False, False, True]
    assert "def include(row):" in row["calls"][-1]["request"]["messages"][-1]["content"]
    assert len(row["events"][-1]["kept"].splitlines()) == 2


@pytest.mark.parametrize("policy", [
    None, lambda *a: None, lambda *a: 1, lambda *a: True,
    lambda i, h, ask: ask("early"), lambda i, h, ask: False if i == 1 else ask(""),
    lambda i, h, ask: False if i == 1 else ask("first") or ask("second"),
])
def test_policy_checks(policy, scripted, tmp_path):
    with pytest.raises(ValueError):
        coding_agent.run(None, tmp_path / "bad", next(cases()), policy=policy, limited=True)


def test_adaptive_check_rejects_ignored_result():
    with pytest.raises(ValueError, match="Boolean"):
        lab.check_policy(lambda *a: False, adaptive=True)


def test_review_uses_no_memory_and_adds_feedback_after_execution(scripted, tmp_path):
    items = lab.practice(None, tmp_path)
    for item, task in zip(items, cases(practice=True), strict=True):
        assert item.feedback == task.feedback()
        row = json.loads((tmp_path / item.project / "run.json").read_text())
        assert row["memory"] == "" and row["events"] == []
        assert item.trace.endswith(row["diff"])
        assert item.feedback not in str(row["calls"])


def test_writer_preview_and_live_match(scripted, reviews, tmp_path, capsys):
    def reflect(items, write):
        return [write(item.project, item.feedback, "question",
                      options=["Option one.", "Option two."]) for item in items]
    lab.preview(reviews, reflect)
    assert "Option one." in capsys.readouterr().out
    items = lab.learn(None, tmp_path, reviews, reflect)
    assert items[0] == Memory("Issues", "feedback", "Option one.")
    call = json.loads((tmp_path / "note-1.json").read_text())["call"]
    assert "feedback\n\nquestion" in call["request"]["messages"][-1]["content"]


@pytest.mark.parametrize("callback", [
    lambda e, w: None, lambda e, w: "string", lambda e, w: [Memory("k", "e", "manual")],
    lambda e, w: [w("k", "e", "i") for _ in range(4)],
    lambda e, w: [w("k", "e", "i")], lambda e, w: [w("", "e", "i")],
    lambda e, w: [w("k", "a" * 1600, "i")],
    lambda e, w: [w("k", "e", "i", options=["Only one."])],
    lambda e, w: [w("k", "e", "i", options=["Same.", "Same."])],
    lambda e, w: [w(k, "e", "i", options=["Common.", k + "."]) for k in PROJECTS],
])
def test_preview_catches_invalid_reflection(reviews, callback):
    with pytest.raises(ValueError):
        lab.preview(reviews, callback)


def test_memory_round_trip_snapshot_and_lookup(tmp_path, reviews, notes):
    book = save(tmp_path / "profile", reviews, notes, sample_book)
    old = book.snapshot()
    book.put("MEMORY", "Corrections", "New convention.")
    reopened = Book(book.path)
    assert old.memory != reopened.snapshot().memory
    hits = reopened.search("REVIEWS")
    assert notes[2] in hits
    assert {(m.key, m.revision) for m in hits} == {("Reviews", 1), ("Reviews", 2), ("Dashboard", 4)}
    assert reopened.search("tomorrow") == []
    assert "feedback" not in old.render() and "Reviews" not in old.render()
    recalled = plan(reopened, PROJECTS, lambda m, snap, query: next(x for x in query("Reviews") if x == notes[2]))
    assert all(notes[2].note in text and "raw evidence" not in text for text in recalled.values())
    with pytest.raises(ValueError, match="from search"):
        plan(book, PROJECTS, lambda *a: "arbitrary note")


def test_budget_includes_recall_and_newlines(tmp_path, reviews, notes):
    book = save(tmp_path / "profile", reviews, notes, sample_book)
    book.put("MEMORY", "Corrections", "x" * 280)
    assert len(book.snapshot().render()) <= 360
    with pytest.raises(ValueError, match="360"):
        plan(book, PROJECTS, lambda m, snap, query: next(x for x in query("Reviews") if x == notes[2]))


def test_archive_is_separate_from_active_preferences(tmp_path, reviews, notes):
    with pytest.raises(ValueError, match="USER"):
        save(tmp_path / "bad", reviews, notes, lambda *a: None)


def test_profile_includes_space_for_archived_note(tmp_path, reviews, notes):
    long_notes = [Memory(m.key, "evidence", "n" * 105) for m in notes]
    with pytest.raises(ValueError, match="shorter notes"):
        save(tmp_path / "long", reviews, long_notes, sample_book)


def test_forgotten_preference_and_corrupted_convention(tmp_path, reviews, notes, capsys):
    book = save(tmp_path / "valid", reviews, notes, sample_book)
    assert lab.archived_project(book) == "Reviews"
    lab.check(book, lambda *args: None)
    assert capsys.readouterr().out.count("Missing preference") == 1

    def corrupted(items, book):
        sample_book(items, book)
        book.put("MEMORY", "Corrections", "Some unrelated entry.")

    with pytest.raises(ValueError, match="convention"):
        save(tmp_path / "corrupted", reviews, notes, corrupted)


def test_comparison_uses_identical_files_and_three_contexts(notes, scripted, tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "ROOT", tmp_path)
    results = lab.compare(notes)
    for m in notes:
        runs = results[m.key]
        assert [r["memory"] for r in runs.values()] == ["", m.evidence, m.note]
        assert all(r["events"] == [] for r in runs.values())
        windows = [[call["choices"] for call in row["calls"]] for row in runs.values()]
        assert windows[0] == windows[1] == windows[2]
        assert len({row["history"] for row in runs.values()}) == 1
        assert all(list(row["tests"]) == ["order"] for row in runs.values())


def test_round_frozen_before_testing_and_reopen(scripted, tmp_path):
    visited = []

    def recall(project, snapshot, search):
        assert not list(tmp_path.glob("run-*/test"))
        visited.append(project)
        return None

    def sample(items, write):
        return [write(e.project, "dummy", "dummy") for e in items]

    rows = lab.challenge(lambda *args: False, sample, sample_book, recall, tmp_path)
    assert visited == list(PROJECTS)
    assert lab.results(tmp_path) == rows
    assert len(rows) == 3
    assert json.loads((tmp_path / "score.json").read_text())["score"] == sum(r["hits"] for r in rows)
    with pytest.raises(FileExistsError):
        lab.challenge(None, None, None, None, tmp_path)


def test_notebook_is_a_clean_exercise():
    book = nbformat.read(LAB / "lab.ipynb", as_version=4)
    nbformat.validate(book)
    code = [c for c in book.cells if c.cell_type == "code"]
    for cell in code:
        assert cell.outputs == [] and cell.execution_count is None
        compile(cell.source, "lab.ipynb", "exec")
    assert sum("raise NotImplementedError" in c.source for c in code) == 5
    assert sum("lab.challenge(" in c.source for c in code) == 1


def test_check_catches_wrong_project_and_duplicate(tmp_path, reviews, notes, capsys):
    book = save(tmp_path / "profile", reviews, notes, sample_book)
    lab.check(book, lambda project, snapshot, search: search("Issues")[0])
    output = capsys.readouterr().out
    assert "Missing preference" in output and "Duplicate preference" in output
    lab.check(book, lambda project, snapshot, search: search("Reviews")[0])
    assert "Wrong project" in capsys.readouterr().out


def test_round_can_resume_after_early_failure(scripted, tmp_path):
    with pytest.raises(ValueError, match="reflect returned None"):
        lab.challenge(lambda *args: False, lambda *args: None, sample_book, None, tmp_path)
    assert not (tmp_path / "score.json").exists()
    assert not list(tmp_path.glob("run-*/test"))


def test_compaction_comparison_uses_same_request_and_actual_tests(scripted, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lab, "ROOT", tmp_path)
    result = lab.compare_compaction(lambda step, *_: step % 2 == 0, lambda *args: False)
    assert result["full"]["history"] == result["adaptive"]["history"]
    assert len(result["fixed"]["history"]) < len(result["full"]["history"])
    assert len({r["memory"] for r in result.values()}) == 1
    for row in result.values():
        lab.inspect_log(row)
    assert "test_display" in capsys.readouterr().out


@pytest.mark.parametrize("bad_recall", [
    lambda p, s, search: None,
    lambda p, s, search: search(p)[0],
    lambda p, s, search: max(search(p), key=lambda hit: hit.revision),
    lambda p, s, search: next((m for m in search(p) if m.key == p), None),
])
def test_stale_or_unrelated_search_hits_fail_the_preview(bad_recall):
    with pytest.raises(ValueError):
        lab.check_recall(bad_recall)


def test_missing_project_has_competing_archive_entries(tmp_path, reviews, notes):
    book = save(tmp_path / "profile", reviews, notes, sample_book)
    for m in notes:
        matches = book.search(m.key)
        assert any(x.key != m.key and x.revision > m.revision for x in matches)
        assert any(x.key == m.key and x.revision < m.revision for x in matches)
        assert matches.count(m) == 1
