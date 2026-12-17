"""Notebook helpers for compaction, reflection and cross-session memory."""

import json
from pathlib import Path
from tempfile import mkdtemp

import coding_agent
from coding_agent import dump, metadata, serve, weights
import refactor
from session_memory import BUDGET, Memory, Snapshot, candidates, plan, save

ROOT = Path(__file__).resolve().parent / "outputs" / "refactor"


def new_run(prefix):
    ROOT.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(dir=ROOT, prefix=prefix + "-"))


def start():
    """Reproduce a single interruption. Even the first failed command runs on disk."""
    path = new_run("demo")
    start = refactor.interrupt(refactor.QUIET, path / "start")
    dump(path / "trajectory.json", start.history)
    print(coding_agent.render(start.history), flush=True)
    with serve(path, weights()) as client:
        raw = coding_agent.run(client, path / "raw", start, "raw")
    budget(raw)
    print("\nThe line the agent read, then the line now on disk")
    for version in (start.buffer, start.files["report.py"]):
        print(next(line.strip() for line in version.splitlines() if "trace =" in line))
    return start


def budget(row):
    limit = row["window"] or coding_agent.WINDOW
    print(f"\n{'Call':<14} {'Input':>6} {'Reserve':>8} {'Room':>6}   ({limit} tokens)")
    calls = row["calls"] + ([row["blocked"]] if row["blocked"] else [])
    for call in calls:
        spare = limit - call["required"]
        marker = "  would overflow" if spare < 0 else ""
        print(f"{call['stage']:<14} {call['tokens']:6} {call['reserve']:8} {spare:6}{marker}")


def check_mask(mask, demo):
    trace = demo.history
    for keep in (0, 1, 2, 8):
        for history in ([], trace[:1], trace[:5], trace, trace + trace[:2]):
            original = [m.copy() for m in history]
            result = mask(original, keep)
            if original != history:
                raise ValueError("Leave the original history unchanged. Copy the message dictionaries too.")
            coding_agent.check_mask(history, result, keep)
    print("Mask checks passed. With keep=1 the agent sees\n")
    print(coding_agent.render(mask([m.copy() for m in trace], 1)))


def check_handoff(handoff, demo):
    """Test the split without a model or a fixed message number."""
    for extra in ([dict(role="assistant", content="Look for other callers.")], []):
        history = demo.history[:3] + extra + demo.history[3:] + extra
        session = coding_agent.Session(None, demo, None, "", coding_agent.WINDOW)
        session.history = [m.copy() for m in history]
        prompts = []

        def preview(older, instruction):
            if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 400:
                raise ValueError("Give summarize a 1–400 character instruction.")
            prompts.append((older, instruction))
            return dict(role="summary", content="(preview)")

        session.compact = preview
        result = coding_agent.manage(session, "handoff", handoff)
    older, instruction = prompts[0]
    prompt = session.prompt(instruction + coding_agent.SUMMARY_LENGTH, older)
    with serve(new_run("preview"), weights()) as client:
        tokens = coding_agent.count_input(client, coding_agent.HANDOFF, prompt)
    room = coding_agent.WINDOW - tokens - coding_agent.SUMMARY_LIMIT
    print(f"Summary · {tokens} input + {coding_agent.SUMMARY_LIMIT} reserved · room {room}")
    if room < 0:
        raise ValueError("Send fewer older messages to summarize, then rerun this cell.")
    print("Handoff checks passed. Your instruction\n" + instruction)
    print("\nAfter compaction\n" + coding_agent.render(result))


def table(rows):
    names = refactor.CHECKS
    print(f"{'Run':<10} " + " ".join(f"{n:>10}" for n in names) + "    Peak   Total")
    for label, row in rows.items():
        if row["blocked"]:
            b = row["blocked"]
            print(f"{label:<10} stopped before {b['stage']} ({b['required']} tokens needed)")
            continue
        marks = ["pass" if row["tests"][n] else "FAIL" for n in names]
        print(f"{label:<10} " + " ".join(f"{mark:>10}" for mark in marks)
              + f" {row['peak']:7} {row['total']:7}")


def decisions(row):
    for i, call in enumerate(row["calls"]):
        print(i, call["stage"], "→", call["text"], f"({call['tokens']} input tokens)")


def inspect_history(row):
    print("History at resume\n" + coding_agent.render(row["kept"]))
    if row["memory"]:
        print("\nSaved context\n" + row["memory"])
    if row["blocked"]:
        budget(row)
        return
    print("\nModel choices")
    decisions(row)
    print("\nChanges since the interruption\n" + (row["diff"] or "(empty patch)"))
    print(row["terminal"].split("\n\n")[0])


def inspect_call(row, index):
    if row["blocked"]:
        budget(row)
        return
    call = row["calls"][index]
    for message in call["request"]["messages"]:
        print(message["content"], end="\n\n")
    print("Model chose", call["text"])


def compare_compaction(demo, mask, handoff):
    path = new_run("resume")
    rows = {}
    with serve(path, weights()) as client:
        for label, policy in [("full", None), ("recent", None), ("mask", mask), ("handoff", handoff)]:
            print(f"Running {label}…", end=" ", flush=True)
            rows[label] = coding_agent.run(client, path / label, demo, label, policy)
    print("\n")
    table(rows)
    return rows


def evidence(start, edits, results):
    """Report observed choices and checks. Never attach a reference patch."""
    return {
        "request": start.task.request,
        "update": start.task.steer,
        "actions": edits.copy(),
        "tests": results["tests"].copy(),
        "output": results["terminal"].split("\n\n")[0],
    }


def review(demo, row):
    """Reuse the actual handoff attempt, or demonstrate a logging bug on perfect runs."""
    if row["blocked"]:
        raise ValueError("No patch to review. Shorten the input to summarize and repeat the comparison.")
    if row["correct"]:
        print("All checks passed. Replaying a supplied failure that skips the event log.")
        folder = new_run("example") / "patch"
        refactor.checkout(folder, demo.files)
        edits = dict(row["edits"], Events="Skip event log")
        refactor.patch(folder, demo, edits)
        attempt = evidence(demo, edits, refactor.check(folder, demo.task))
    else:
        attempt = evidence(demo, row["edits"], row)
    print(json.dumps(attempt, indent=2, ensure_ascii=False))
    return attempt


def raw_feedback(attempt):
    choices = ", ".join(attempt["actions"].values())
    verdicts = ", ".join(f"{k} {'passed' if v else 'failed'}" for k, v in attempt["tests"].items())
    return f"{choices}.\n{verdicts}.\n{attempt['output']}"


def reflection_prompt(attempt, reflect):
    prompts = []

    def write(evidence, instruction):
        if prompts:
            raise ValueError("Call write once per attempt.")
        if not all(isinstance(x, str) and x.strip() for x in (evidence, instruction)):
            raise ValueError("Give write a description of the evidence and an instruction.")
        if len(evidence) + len(instruction) > 1000:
            raise ValueError("Use at most 1,000 characters for evidence and instruction together.")
        prompts.append(evidence + "\n\n" + instruction)
        return prompts[0]

    result = reflect(json.loads(json.dumps(attempt)), write)
    if not prompts or result != prompts[0]:
        raise ValueError("Return the result of write(evidence, instruction).")
    return result


def preview(attempt, reflect):
    print("Reflection prompt\n" + reflection_prompt(attempt, reflect))


def reflect_once(client, path, start, attempt, reflect):
    """The reflection is itself a model call, subject to the same window."""
    session = coding_agent.Session(client, start, None, "", coding_agent.WINDOW)
    prompt = reflection_prompt(attempt, reflect)
    try:
        note = session.call("reflect", prompt, None, 80)
    except coding_agent.WindowFull as exc:
        raise ValueError("Reflection prompt too long. Include less evidence.") from exc
    call = session.calls[0]
    dump(path / "reflection.json", dict(attempt=attempt, call=call))
    print(f"Reflection · {call['tokens']} input tokens\n{note}", flush=True)
    if call["finish"] == "length":
        print("The note reached its reply limit. Try asking for a shorter reflection.")
    return note


def retry(demo, first, attempt, reflect):
    """Branch from the same files and retained conversation in all three conditions."""
    path = new_run("retry")
    rows = {}
    with serve(path, weights()) as client:
        note = reflect_once(client, path, demo, attempt, reflect)
        for label, text in [("fresh", ""), ("feedback", raw_feedback(attempt)), ("reflection", note)]:
            print(f"Running {label}…", end=" ", flush=True)
            history = list(first["kept"])
            if text:
                history.append(dict(role=label, content=text))
            rows[label] = coding_agent.run(client, path / label, demo, "retry", retry_context=history)
    print("\n")
    table(rows)
    return note, rows


def store(attempt, note, remember):
    book = save(new_run("profile") / "memory", attempt, note, remember)
    print(book.path)
    print(book.snapshot().render())
    return book


def check_recall(recall):
    """A keyword in a note need not be the key of that note."""
    snapshot = Snapshot("Editing: Reopen files.", "Trace: Save the Events summary.")
    current = Memory("Events", "recent review", "Current rule.", 7)
    older = Memory("Events", "earlier review", "Old rule.", 3)
    unrelated = Memory("Website", "Compare Events and Trace.", "Another rule.", 9)

    def check_one(area, matches, expected):
        def search(query):
            if area == "Trace":
                raise ValueError("Skip search when the key is already in MEMORY.")
            return matches.copy() if query.casefold() == area.casefold() else []

        try:
            hit = recall(area, snapshot, search)
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Check active keys and missing matches for {area}.") from exc
        if hit != expected:
            raise ValueError(f"Unexpected result for {area}. Check the key, revision and active entries.")

    for hits in ([older, current, unrelated], [current, unrelated, older]):
        check_one("Events", hits, current)
    check_one("Trace", [unrelated], None)
    check_one("Events", [unrelated], None)
    check_one("Events", [], None)
    print("Recall checks passed.")


def check(book, recall):
    check_recall(recall)
    text = plan(book, recall)
    print(f"\nFresh session · {len(text)}/{BUDGET} characters\n{text}")


def transfer(handoff, book, recall):
    path = new_run("transfer")
    start = refactor.interrupt(refactor.JSON, path / "start")
    print(start.task.request, start.task.steer, sep="\n", flush=True)
    rows = {}
    with serve(path, weights()) as client:
        for label, context in [("none", ""), ("memory", plan(book, recall))]:
            rows[label] = coding_agent.run(client, path / label, start, "handoff", handoff, context)
    table(rows)
    return rows


def challenge(handoff, reflect, book, recall, output=None):
    """One common task and at most one retry. Reopening a score makes no model calls."""
    path = Path(output) if output is not None else ROOT / "round"
    score = path / "score.json"
    if score.exists():
        print("Opening the saved round.")
        return results(path)
    memory = plan(book, recall)
    path.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(dir=path, prefix="run-"))
    dump(run / "metadata.json", metadata())
    start = refactor.interrupt(refactor.ERRORS, run / "start")
    print(start.task.request, start.task.steer, sep="\n", flush=True)
    with serve(run, weights()) as client:
        last = "first"
        row = coding_agent.run(client, run / last, start, "handoff", handoff, memory)
        if not row["correct"] and not row["blocked"]:
            attempt = evidence(start, row["edits"], row)
            note = reflect_once(client, run, start, attempt, reflect)
            history = row["kept"] + [dict(role="reflection", content=note)]
            last = "retry"
            row = coding_agent.run(client, run / last, start, "retry", memory=memory, retry_context=history)
    if row["blocked"]:
        print("No score saved. Shorten the context and run the challenge again.")
        budget(row)
        return {name: json.loads((run / name / "run.json").read_text(encoding="utf-8"))
                for name in ("first", "retry") if (run / name / "run.json").exists()}
    with score.open("x", encoding="utf-8") as f:
        json.dump(dict(score=row["hits"], run=run.name, last=last), f)
    return results(path)


def results(output=None):
    path = Path(output) if output is not None else ROOT / "round"
    score = json.loads((path / "score.json").read_text(encoding="utf-8"))
    folder = path / score["run"]
    rows = {name: json.loads((folder / name / "run.json").read_text(encoding="utf-8"))
            for name in ("first", "retry") if (folder / name / "run.json").exists()}
    table(rows)
    print(f"{score['score']}/5 checks passed on the last attempt")
    return rows


def revise(demo, previous, handoff):
    """Try one change to the compression instructions without rerunning the controls."""
    path = new_run("revise")
    with serve(path, weights()) as client:
        row = coding_agent.run(client, path / "revised", demo, "handoff", handoff)
    if row["kept"]:
        print("Revised summary\n" + row["kept"][0]["content"])
    table({"original": previous, "revised": row})
    if row["blocked"]:
        raise ValueError("Shorten the selection in Exercise 2, then rerun this revised handoff.")
    return row
