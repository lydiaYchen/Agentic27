"""Offline checks for the supplied Lab 5 infrastructure."""
from pathlib import Path
import sys

import nbformat
import pytest
import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
import practice
from coding import LABELS, questions, check, grade, run_case
sys.path.pop(0)


def test_question_sets_and_partial_checker():
    train = questions(0, 24)
    tasks = train + practice.unseen(train, 24)
    assert len({t.name for t in tasks}) == 48
    assert len({t.prompt() for t in tasks}) == 48
    for t in tasks:
        assert t.prompt().splitlines()[1:] == t.prompt(False).splitlines()
        accepted = [a for a in LABELS if not check(t, a).startswith("Failed")]
        assert len(accepted) == 2
        assert sum(grade(t, a) for a in accepted) == 1
        assert sum(grade(t, a) for a in LABELS) == 1


def test_displayed_lines_match_executed_patches():
    import inspect
    for bug in questions(0, 48):
        assert len(set(bug.line(a) for a in LABELS)) == 4
        for a in LABELS:
            fn = bug.patches[a][1]
            assert bug.line(a).removeprefix("return ") in inspect.getsource(fn)
            assert bug.line(a) in bug.prompt()


def test_playlist_and_errors():
    recent, _, _, average = questions(0, 4)
    assert recent.run("A", [1, 2, 3], 0) == [1, 2, 3]
    assert recent.run("D", [1, 2, 3], 0) == []
    assert check(recent, "A") == check(recent, "D")
    assert not grade(recent, "A") and grade(recent, "D")
    empty = next(case for case in average.cases if case[0] == ([],))
    outcomes = [run_case(average, a, empty) for a in LABELS]
    assert (False, "ZeroDivisionError") in outcomes
    assert any(passed for passed, _ in outcomes)


def test_model_only_receives_the_visible_test():
    class Recorder:
        def __init__(self):
            self.requests = []

        def logits(self, prompts):
            self.requests.append(prompts)
            return torch.zeros(len(prompts), 4)

        def revision_scores(self, prompts):
            return self.logits(prompts), torch.zeros(len(prompts), 3)

        def cost(self, prompt):
            return 1

    reader = Recorder()
    tasks = questions(0, 48)
    trials, _, _ = practice.collect(reader, tasks, seed=100)
    first, revised = reader.requests
    for bug, trial, original, prompt in zip(tasks, trials, first, revised, strict=True):
        assert original == bug.prompt()
        assert prompt == (
            f"{original}\nDraft {trial.draft}: {bug.line(trial.draft)}"
            f"\n{check(bug, trial.draft)}\nFinal letter?"
        )


def test_train_filters_targets_and_preserves_original():
    initial = torch.zeros(4, 2)
    features = torch.eye(2)
    seen = []

    def step(x, y, weights, optimizer):
        assert y.tolist() == [3]
        assert x.tolist() == [[0, 1]]
        seen.append(weights.detach().clone())
        with torch.no_grad():
            weights[3, 1] += 1

    trained = practice.train(initial, features, [None, "D"], step, steps=2, rate=1)
    assert len(seen) == 2
    assert not initial.any() and not trained.requires_grad
    assert practice.choices(features, trained) == ["A", "D"]
    with pytest.raises(ValueError):
        practice.train(initial, features, [None, None], step, steps=2, rate=1)


def test_comparison_uses_original_final_choice_and_counts_both_changes(capsys):
    bug = questions(0, 1)[0]
    trial = practice.Trial(bug, "A", check(bug, "A"), "D", 10)
    trials = [trial, trial]
    features = torch.eye(2)
    initial = torch.tensor([[1., 0.], [0., 0.], [0., 0.], [0., 1.]])
    trained = initial.flip(1)
    table = practice.compare_weights(trials, features, initial, {"trained": trained})
    assert table.loc["original"].to_dict() == dict(correct=1, fixes=0, regressions=0)
    assert table.loc["trained"].to_dict() == dict(correct=1, fixes=1, regressions=1)
    practice.show_results(trials, features, initial, trained)
    assert capsys.readouterr().out.count("should give []") == 2


def test_compare_methods_uses_same_draft_and_one_visible_test():
    bug = questions(0, 1)[0]
    trial = practice.Trial(bug, "A", check(bug, "A"), "D", 10)
    calls = []

    def reflect(problem, draft):
        assert (problem, draft) == (bug, "A")
        calls.append(("follow-up", 13, "D"))
        return "D"

    def repair(problem, draft, tests):
        assert (problem, draft) == (bug, "A")
        assert tests == bug.cases[:1]
        return draft

    table = practice.compare_methods([trial], reflect, repair, calls)
    assert table.tokens.tolist() == [10, 23, 10]
    assert table.extra_calls.tolist() == [0, 1, 0]
    assert table.fixes.tolist() == [0, 1, 0]
    assert table.accuracy.tolist() == [0, 1, 0]


def test_summary_counts_both_directions():
    pairs = [(True, False), (False, True), (False, True), (True, True)]
    assert practice.summarize(pairs) == dict(fixes=2, regressions=1, accuracy=0.75)


def test_student_notebook():
    book = nbformat.read(LAB / "lab.ipynb", as_version=4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
            assert not cell.outputs and cell.execution_count is None
            assert "solved" not in cell.source
            if "TODO" in cell.source:
                assert "raise NotImplementedError" in cell.source


def test_no_change_shows_a_remaining_failure(capsys):
    bug = questions(0, 1)[0]
    trial = practice.Trial(bug, "A", check(bug, "A"), "A", 10)
    rows = torch.zeros(4, 2)
    practice.show_results([trial], torch.ones(1, 2), rows, rows)
    output = capsys.readouterr().out
    assert "Every patch stayed the same" in output
    assert "should give [], got" in output
