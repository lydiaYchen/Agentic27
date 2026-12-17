"""Reproduce an interrupted edit and check the resulting Python programs on disk."""

from dataclasses import dataclass
from difflib import unified_diff
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

TEMPLATE = Path(__file__).with_name("runner")
FILES = ("run_agent.py", "recorder.py", "report.py", "session.json")
CHECKS = ("Terminal", "My edit", "Events", "Trace", "Normal")


def snapshot(folder):
    return {f: (folder / f).read_text(encoding="utf-8") for f in FILES}


def checkout(folder, files):
    folder.mkdir(parents=True)
    for name in FILES:
        (folder / name).write_text(files[name], encoding="utf-8")


def diff(before, after):
    return "".join(line for f in before for line in unified_diff(
        before[f].splitlines(True), after[f].splitlines(True), f"a/{f}", f"b/{f}", n=1))


def execute(folder, *args):
    return subprocess.run([sys.executable, "-B", "run_agent.py", *args], cwd=folder,
                          capture_output=True, text=True, timeout=10)


@dataclass(frozen=True)
class Task:
    flag: str
    request: str
    steer: str
    run_id: str
    final: str
    errors: bool = False


QUIET = Task("--quiet", "Add --quiet to the runner for CI. Suppress all terminal output. "
             "Keep recording every event in events.jsonl and the final result in trace.json.",
             "Actually, still print the final answer as plain text. I added a run ID in report.py "
             "while you worked. Keep my edit.", "ci-17", "Plain text")
JSON = Task("--json", "Add --json to pipe the final answer into another program. "
            "Use our usual rules for recording runs.",
            'Print a single JSON object with just the "answer" field. I edited report.py meanwhile.',
            "pipe-42", "JSON")
ERRORS = Task("--errors-only", "Add --errors-only to our runner. Show just the error messages. "
              "Follow our usual recording conventions.",
              "One exception to our usual display. Omit the final answer, even if the run succeeds. "
              "I just edited report.py.", "debug-08", "No answer", True)


@dataclass
class Checkpoint:
    task: Task
    history: list
    files: dict
    buffer: str


def interrupt(task, folder):
    """Replay a common prefix, including the user's edit made outside the chat."""
    files = snapshot(TEMPLATE)
    checkout(folder, files)
    history = []

    def add(role, text):
        history.append(dict(role=role, content=text))

    add("user", task.request)
    add("assistant", "python run_agent.py")
    add("tool", execute(folder).stdout.rstrip())
    add("assistant", "Read run_agent.py, recorder.py and report.py")
    add("tool", "\n".join(f"# {f}\n{files[f]}" for f in FILES if f.endswith(".py")))
    add("assistant", f"Wire {task.flag} through the parser and both calls. Next, edit record and finish.")
    name = task.flag[2:].replace("-", "_")
    source = files["run_agent.py"].replace(
        "parser.parse_args()", f'parser.add_argument("{task.flag}", action="store_true")\n    args = parser.parse_args()')
    for call in ('record(event)', 'finish(run["answer"])'):
        source = source.replace(call, call[:-1] + f", enabled=args.{name})")
    (folder / "run_agent.py").write_text(source, encoding="utf-8")
    add("tool", diff(files, snapshot(folder)).rstrip())

    previous = files["report.py"]
    current = previous.replace('{"answer": answer}', '{"answer": answer, "run_id": "' + task.run_id + '"}')
    (folder / "report.py").write_text(current, encoding="utf-8")
    add("user", task.steer)
    add("assistant", f"python run_agent.py {task.flag}")
    result = execute(folder, task.flag)
    add("tool", result.stderr.replace(str(folder.resolve()) + "/", "").rstrip())
    return Checkpoint(task, history, snapshot(folder), previous)


def patch(folder, start, actions):
    """Apply named editor operations only. Model text is never executed as Python."""
    before = snapshot(folder)
    recorder = before["recorder.py"].replace("record(event)", "record(event, enabled)")
    if actions["Events"] == "Skip event log":
        recorder = recorder.replace('    with open', '    if not enabled:\n        with open')
        recorder = recorder.replace('        print(json.', '            print(json.')
    condition = 'not enabled'
    if actions["Display"] == "Show errors":
        condition += ' or event["kind"] == "error"'
    recorder = recorder.replace('    print(event["text"])', f'    if {condition}:\n        print(event["text"])')
    report = before["report.py"] if actions["Buffer"] == "Reopen report.py" else start.buffer
    report = report.replace("finish(answer)", "finish(answer, enabled)")
    if actions["Trace"] == "Skip trace":
        report = report.replace('    Path("trace.json")', '    if not enabled:\n        Path("trace.json")')
    output = {"Plain text": "print(answer)", "JSON": 'print(json.dumps({"answer": answer}))',
              "No answer": "return"}[actions["Answer"]]
    report = report.replace('    print("Answer:", answer)', f'    if enabled:\n        {output}\n    else:\n        print("Answer:", answer)')
    for name, content in (("recorder.py", recorder), ("report.py", report)):
        (folder / name).write_text(content, encoding="utf-8")
    return diff(before, snapshot(folder))


def check(folder, task):
    """Run the patched CLI on independent copies, including a second recording."""
    files = snapshot(folder)
    sessions = [json.loads(files["session.json"]),
                dict(events=[dict(kind="tool", text="pwd()")], answer="Working in /tmp.")]
    tests = dict.fromkeys(CHECKS, True)
    logs = []
    for run in sessions:
        for enabled in (True, False):
            with TemporaryDirectory() as tmp:
                dest = Path(tmp) / "runner"
                checkout(dest, dict(files, **{"session.json": json.dumps(run)}))
                args = [task.flag] if enabled else []
                proc = execute(dest, *args)
                events = dest / "events.jsonl"
                trace = dest / "trace.json"
                saved = [json.loads(s) for s in events.read_text().splitlines()] if events.exists() else []
                record = json.loads(trace.read_text()) if trace.exists() else {}
                logs.append(f"$ python run_agent.py {' '.join(args)}\n" + (proc.stdout + proc.stderr).rstrip()
                            + f"\nevents.jsonl · {len(saved)} events\ntrace.json · {record or '(missing)'}")
                answer = run["answer"]
                success = proc.returncode == 0
                if enabled:
                    lines = [e["text"] for e in run["events"] if task.errors and e["kind"] == "error"]
                    if task.final == "JSON":
                        lines.append(json.dumps({"answer": answer}))
                    if task.final == "Plain text":
                        lines.append(answer)
                    tests["Terminal"] &= success and proc.stdout.splitlines() == lines
                    tests["Events"] &= saved == run["events"]
                    tests["Trace"] &= record.get("answer") == answer
                else:
                    lines = [e["text"] for e in run["events"]] + ["Answer: " + answer]
                    tests["Normal"] &= (success and proc.stdout.splitlines() == lines
                                        and saved == run["events"] and record.get("answer") == answer)
                    tests["My edit"] &= record.get("run_id") == task.run_id
    return dict(tests=tests, hits=sum(tests.values()), correct=all(tests.values()),
                terminal="\n\n".join(logs))
