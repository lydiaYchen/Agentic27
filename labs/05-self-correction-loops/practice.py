"""Collect practice attempts and compare revisions on the same prompts."""
from dataclasses import dataclass

import pandas as pd
import torch

from coding import LABELS, check, draw, followup, grade, run_case


@dataclass(frozen=True)
class Trial:
    question: object
    draft: str
    feedback: str
    revision: str
    draft_cost: int

    def verdict(self):
        return grade(self.question, self.draft), grade(self.question, self.revision)


def collect(reader, tasks, seed):
    prompts = [t.prompt() for t in tasks]
    first = reader.logits(prompts)
    drafts = draw(first, seed)
    hints = [check(t, d) for t, d in zip(tasks, drafts)]
    requests = [followup(t, d, h) for t, d, h in zip(tasks, drafts, hints)]
    scores, features = reader.revision_scores(requests)
    revisions = draw(scores, seed + 100)
    trials = [
        Trial(t, d, h, r, reader.cost(prompt))
        for t, d, h, r, prompt in zip(tasks, drafts, hints, revisions, prompts, strict=True)
    ]
    return trials, first, features


def summarize(verdicts):
    """Count fixes and regressions for the practice comparison and challenge."""
    verdicts = list(verdicts)
    _, last = zip(*verdicts)
    fixes = sum(not a and b for a, b in verdicts)
    return dict(fixes=fixes, regressions=sum(a and not b for a, b in verdicts),
                accuracy=sum(last) / len(last))


def compare_methods(trials, reflect, repair, calls):
    """Run student methods on the same drafts with one visible test per function."""
    rows = []
    for name, method in [
        ("keep", lambda t: t.draft),
        ("reflect", lambda t: reflect(t.question, t.draft)),
        ("repair", lambda t: repair(t.question, t.draft, t.question.cases[:1])),
    ]:
        verdicts = []
        tokens = extra = 0
        for t in trials:
            calls.clear()
            final = method(t)
            if final not in LABELS or len(final) != 1:
                raise ValueError(f"{name} must return one letter A–D")
            tokens += t.draft_cost + sum(cost for _, cost, _ in calls)
            extra += len(calls)
            verdicts.append((grade(t.question, t.draft), grade(t.question, final)))
        rows.append(dict(method=name, extra_calls=extra, tokens=tokens, **summarize(verdicts)))
    return pd.DataFrame(rows).set_index("method")


def unseen(practice_tasks, count):
    from coding import questions

    tasks = questions(24, count)
    if len(tasks) != count or {q.name for q in tasks} & {q.name for q in practice_tasks}:
        raise ValueError("Need distinct challenge functions")
    return tasks


def train(initial, features, targets, train_step, steps, rate):
    """Start from fresh rows and skip examples without a training target."""
    if len(targets) != len(features):
        raise ValueError("Supply one target per prompt, including skipped prompts.")
    keep = [i for i, letter in enumerate(targets) if letter is not None]
    if not keep:
        raise ValueError("Choose at least one practice example.")
    x = features[keep]
    y = torch.tensor([LABELS.index(targets[i]) for i in keep])
    weights = initial.clone().requires_grad_()
    # Scale the step to the average squared length of the input vectors.
    optimizer = torch.optim.SGD([weights], lr=rate / x.square().sum(1).mean().item())
    for _ in range(steps):
        train_step(x, y, weights, optimizer)
    return weights.detach()


def choices(features, weights):
    return [LABELS[i] for i in (features @ weights.T).argmax(1).tolist()]


def compare_weights(trials, features, initial, models):
    """Use the highest-scoring revision both before and after training."""
    def results(weights):
        return [grade(t.question, a) for t, a in
                zip(trials, choices(features, weights), strict=True)]

    original = results(initial)
    rows = []
    for name, weights in {"original": initial, **models}.items():
        final = results(weights)
        counts = summarize(zip(original, final))
        rows.append(dict(model=name, correct=sum(final), fixes=counts["fixes"],
                         regressions=counts["regressions"]))
    return pd.DataFrame(rows).set_index("model")


def show_change(problem, before, after):
    print(problem.report)
    print("Before", problem.line(before))
    print("After ", problem.line(after))
    for case in problem.cases:
        old_ok, old = run_case(problem, before, case)
        new_ok, new = run_case(problem, after, case)
        if old_ok != new_ok:
            args, expected = case
            print(f"{problem.name}({', '.join(map(repr, args))}) should give {expected!r}")
            print(f"Before {old} → after {new}")
            break


def show_results(trials, features, initial, trained):
    before = choices(features, initial)
    after = choices(features, trained)
    changed = False
    for t, a, b in zip(trials, before, after, strict=True):
        if grade(t.question, a) != grade(t.question, b):
            changed = True
            show_change(t.question, a, b)
            print()
    if changed:
        return

    if before == after:
        print("Every patch stayed the same.")
    else:
        print("Some patches changed, but the same functions passed.")
    for t, letter in zip(trials, after):
        for case in t.question.cases:
            passed, actual = run_case(t.question, letter, case)
            if not passed:
                args, expected = case
                print(t.question.report)
                print(t.question.line(letter))
                print(f"{t.question.name}({', '.join(map(repr, args))}) "
                      f"should give {expected!r}, got {actual}")
                return
