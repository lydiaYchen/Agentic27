"""Notebook helpers for compaction, reflection and cross-session memory."""

import json
from dataclasses import asdict
from pathlib import Path
import re
from tempfile import TemporaryDirectory, mkdtemp

import coding_agent
from coding_agent import dump, metadata, serve, weights
from queues import PROJECTS, cases
from session_memory import BUDGET, Example, Memory, Snapshot, plan, save

ROOT = Path(__file__).resolve().parent / "outputs"


def new_run(prefix):
    ROOT.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(dir=ROOT, prefix=prefix + "-"))


def sample():
    task = next(cases())
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "demo"
        task.create(path)
        return task.observe(path)


def log():
    print(next(cases()).request, "Sort by highest priority first.")
    for i, result in enumerate(sample(), 1):
        print(f"\n[{i}] {result}")


def check_policy(policy, *, adaptive):
    """Check the callback contract without giving away a rubric."""
    observations = sample()
    for i in range(1, 5):
        text = "\n".join(observations[:i])
        for simulated in (True, False):
            prompts = []

            def decide(rubric):
                if not isinstance(rubric, str) or not 1 <= len(rubric.strip()) <= 400:
                    raise ValueError("Give decide a rubric of 1–400 characters.")
                prompts.append(rubric)
                return simulated

            result = policy(i, text, decide)
            if i % 2:
                if prompts or result is not False:
                    raise ValueError("After odd commands return False without calling decide.")
                continue
            if adaptive and (len(prompts) != 1 or result is not simulated):
                raise ValueError("At each checkpoint call decide once and return its Boolean answer.")
            if not adaptive and (prompts or result is not True):
                raise ValueError("At each scheduled checkpoint, compact without calling decide.")
        print(f"After command {i}:", prompts[0] if prompts else ("compact" if result else "continue"))


def show(row):
    print(f"{row['project']} · {row['hits']}/{len(row['tests'])} tests · "
          f"peak {row['peak']}, total {row['total']} input tokens")
    print("  ".join(f"{name} {'PASS' if ok else 'FAIL'}" for name, ok in row["tests"].items()))


def inspect_log(row):
    for event in row["events"]:
        action = "compact" if event["compact"] else "continue"
        print(f"After command {event['after']} → {action}", "(required)" if event["forced"] else "")
        if event["compact"]:
            print(event["kept"])
    if row["events"]:
        print("Maintainer comment", row["events"][2]["before"].splitlines()[-1], sep="\n")
    print(row["diff"])
    print("$ python -m unittest -v test_viewer")
    print(row["terminal"].split("\n\n")[0])


def decisions(row):
    for i, call in enumerate(row["calls"]):
        print(i, call["stage"], "→", call["text"], f"({call['tokens']} tokens)")


def inspect_call(row, index):
    call = row["calls"][index]
    print(call["request"]["messages"][-1]["content"])
    print("Model chose", call["text"])


def compare_compaction(fixed, adaptive):
    path = new_run("timing")
    task = next(cases())
    rows = {}
    with serve(path, weights()) as client:
        for label, policy in [("full", None), ("fixed", fixed), ("adaptive", adaptive)]:
            print(label, flush=True)
            row = coding_agent.run(client, path / label, task,
                                  "Sort by highest priority first.", policy)
            rows[label] = row
            print("Summaries after commands", [e["after"] for e in row["events"] if e["compact"]])
            show(row)
    return rows


def practice(client, folder, final=False):
    examples = []
    for task in cases(final, practice=True):
        row = coding_agent.run(client, folder / task.project, task)
        trace = row["history"] + "\n" + row["diff"]
        item = Example(task.project, task.request, trace, row["correct"], task.feedback())
        dump(folder / task.project / "review.json", asdict(item))
        examples.append(item)
        print("Reviewed", item.project, flush=True)
    return tuple(examples)


def prepare():
    path = new_run("reviews")
    with serve(path, weights()) as client:
        return practice(client, path)


def collect(examples, reflect, generate):
    """Use the same checks for a preview and a live run."""
    written = []
    menus = []

    def write(key, evidence, instruction, *, options=None):
        if len(written) >= 3:
            raise ValueError("Use at most three calls to write.")
        validate_prompt(key, evidence, instruction, options)
        menus.append(tuple(options or ()))
        if menus[-1] != menus[0]:
            raise ValueError("Use the same options, in the same order, for every review.")
        item = generate(key, evidence, instruction, options, len(written) + 1)
        written.append(item)
        return item

    result = reflect(examples, write)
    if result is None:
        raise ValueError("reflect returned None. Return your list of memories after the loop.")
    if not isinstance(result, (list, tuple)):
        raise ValueError("Return a list of three memories.")
    items = tuple(result)
    if not items or any(item not in written for item in items):
        raise ValueError("Return the three complete memory objects created by write.")
    if sorted(item.key for item in items) != sorted(PROJECTS):
        raise ValueError("Return one note per project. Use Issues, Builds and Reviews as keys.")
    return items


def preview(examples, reflect):
    """Try the student's grouping and prompt without calling LFM3."""
    def sample(key, evidence, instruction, options, number):
        if number == 1:
            print("First prompt", evidence, instruction, sep="\n\n")
            if options:
                print("Options", options)
        return Memory(key, evidence, "(preview)")

    items = collect(examples, reflect, sample)
    print("\nReturned keys", [item.key for item in items])


def validate_prompt(key, evidence, instruction, options):
    if not all(isinstance(s, str) and s.strip() for s in (key, evidence, instruction)):
        raise ValueError("Pass nonempty strings for key, evidence and instruction.")
    if options is not None:
        if (not isinstance(options, (tuple, list)) or not 2 <= len(options) <= 5
                or any(not isinstance(x, str) or not re.fullmatch(r"[A-Z][a-zA-Z ,'-]{3,83}\.", x)
                       for x in options) or len(set(options)) != len(options)):
            raise ValueError("Use 2–5 distinct sentences of 5–85 characters. Start with a capital and end with a period.")
    if len(evidence) + len(instruction) > 1600:
        raise ValueError("Keep evidence and instruction together within 1600 characters.")


def learn(client, folder, examples, reflect):
    def generate(key, evidence, instruction, options, number):
        system = "Infer a coding preference for a future patch from the review. Write one short instruction."
        prompt = f"{evidence}\n\n{instruction}"
        if options:
            prompt += "\nChoose one rule:\n" + "\n".join(options)
            call = coding_agent.ask(client, system, prompt, options, 72)
        else:
            system = "Write one short imperative in at most seven words. Name the sort key and direction. No explanation."
            grammar = """root ::= [A-Z] [a-zA-Z ,'-]{3,83} "." """
            call = coding_agent.generate(client, system, prompt, grammar, 72)
        if not call["text"] or not call["text"].endswith("."):
            raise ValueError("Incomplete note. Try a more specific instruction.")
        item = Memory(key, evidence, call["text"])
        dump(folder / f"note-{number}.json", dict(item=asdict(item), call=call))
        return item

    items = collect(examples, reflect, generate)
    dump(folder / "memory.json", [asdict(item) for item in items])
    return items


def build(examples, reflect):
    path = new_run("notes")
    with serve(path, weights()) as client:
        return learn(client, path, examples, reflect)


def store(examples, notes, remember):
    book = save(new_run("store") / "profile", examples, notes, remember)
    print(book.path)
    print(book.snapshot().render())
    return book


def archived_project(book):
    """Find the preference deliberately left out of the two active slots."""
    keys = {line.split(": ", 1)[0] for line in book.snapshot().user.splitlines()}
    return next(m for m in PROJECTS if m not in keys)


def check_recall(recall):
    """Check ambiguous matches even when the student's active slots hide them."""
    snapshot = Snapshot("Builds: Refer to the Issues queue.", "")
    current = Memory("Issues", "recent review", "Most urgent first.", 7)
    older = Memory("Issues", "earlier review", "Oldest first.", 3)
    unrelated = Memory("Dashboard", "Compare Issues with Builds.", "One line per team.", 9)

    def check_one(project, matches, expected):
        def search(query):
            return matches.copy() if query.casefold() == project.casefold() else []

        try:
            hit = recall(project, snapshot, search)
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Check how you handle missing or unrelated matches for {project}.") from exc
        if hit != expected:
            raise ValueError(f"Unexpected result for {project}. Check the key, revision and whether "
                             "the preference is already in the snapshot.")

    for hits in ([older, current, unrelated], [current, unrelated, older]):
        check_one("Issues", hits, current)
    check_one("Builds", [Memory("Builds", "review", "Latest first.")], None)
    check_one("Reviews", [Memory("Dashboard", "Summarize Reviews.", "One line per team.")], None)
    check_one("Deployments", [], None)
    print("Recall checks passed.")


def check(book, recall):
    plans = plan(book, PROJECTS, recall)
    active = set(book._read("USER"))
    for project, text in plans.items():
        print(f"\n{project} · {len(text)}/{BUDGET} characters\n{text}")
        keys = [line.split(": ", 1)[0] for line in text.splitlines()]
        if project not in keys:
            print("Missing preference. Check your search query and return value.")
        if len(keys) != len(set(keys)):
            print("Duplicate preference. Check which project the session needs before searching.")
        if any(key not in (project, "Corrections") and key not in active for key in keys):
            print("Wrong project recalled. Check the key of the memory you returned.")


def compare(notes):
    """Isolate reflection from compaction and storage for a matched comparison."""
    path = new_run("compare")
    rows = {}
    with serve(path, weights()) as client:
        for task in cases(order_only=True):
            item = next(m for m in notes if m.key == task.project)
            print(f"\n{task.project} · {item.note}", flush=True)
            rows[task.project] = {}
            for label, text in [("none", ""), ("raw", item.evidence), ("note", item.note)]:
                print(label, flush=True)
                row = coding_agent.run(client, path / task.project / label, task, text)
                rows[task.project][label] = row
                show(row)
    for label in ("none", "raw", "note"):
        print(f"{label} · {sum(r[label]['tests']['order'] for r in rows.values())}/3 order tests")
    return rows


def rehearse(policy, book, recall, project):
    task = next(t for t in cases() if t.project == project)
    memory = plan(book, PROJECTS, recall)[project]
    path = new_run("rehearsal")
    with serve(path, weights()) as client:
        row = coding_agent.run(client, path / project, task, memory, policy, limited=True)
    show(row)
    return row


def challenge(policy, reflect, remember, recall, output=None):
    path = Path(output) if output is not None else ROOT / "round"
    score = path / "score.json"
    if score.exists():
        raise FileExistsError("Already scored. Use lab.results() to reopen your round.")
    path.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(dir=path, prefix="run-"))
    dump(run / "metadata.json", metadata())
    rows = []
    with serve(run, weights()) as client:
        examples = practice(client, run / "practice", final=True)
        notes = learn(client, run, examples, reflect)
        for item in notes:
            print(f"{item.key} · {item.note}", flush=True)
        book = save(run / "profile", examples, notes, remember)
        plans = plan(book, PROJECTS, recall)
        for task in cases(final=True):
            row = coding_agent.run(client, run / "test" / task.project, task,
                                  plans[task.project], policy, limited=True)
            rows.append(row)
            print("Finished", task.project, flush=True)
    with score.open("x", encoding="utf-8") as f:
        json.dump(dict(score=sum(r["hits"] for r in rows), run=run.name), f)
    return results(path)


def results(output=None):
    path = Path(output) if output is not None else ROOT / "round"
    score = json.loads((path / "score.json").read_text(encoding="utf-8"))
    folder = path / score["run"] / "test"
    rows = [json.loads((folder / m / "run.json").read_text(encoding="utf-8")) for m in PROJECTS]
    for row in rows:
        show(row)
    print(f"{score['score']}/9 tests · {sum(r['correct'] for r in rows)}/3 complete patches")
    return rows
