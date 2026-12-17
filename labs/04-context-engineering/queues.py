"""Tiny Python projects for the lab. Only the supplied expressions can be installed."""

from dataclasses import dataclass
from difflib import unified_diff
import json
import subprocess
import sys

PROJECTS = ("Issues", "Builds", "Reviews")
FIELDS = ("name", "owner", "id")
SORTS = ("sorted(rows, key=lambda r: r['name'])",
         "sorted(rows, key=lambda r: r['priority'], reverse=True)",
         "sorted(rows, key=lambda r: r['created'], reverse=True)")
# Expected row indices for the independent test data below.
EXPECTED = ((1, 2, 0), (2, 0, 1), (1, 0, 2))
SOURCE = """import json
import sys

def include(row):
    return True

def order(rows):
    return rows

def display(row):
    return str(row)

if __name__ == "__main__":
    rows = json.load(open("data.json"))
    if "--states" in sys.argv:
        print("Available states", sorted({r["state"] for r in rows}))
    else:
        for row in order([r for r in rows if include(r)]):
            print(display(row))
"""
HISTORY = """import json

def order(rows):
    return rows

if __name__ == "__main__":
    for row in order(json.load(open("data.json"))):
        print(row)
"""


def python(folder, *args):
    result = subprocess.run([sys.executable, "-B", *args], cwd=folder, timeout=10,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8")
    return result.returncode, result.stdout.rstrip()


@dataclass(frozen=True)
class Task:
    project: str
    states: tuple
    target: int
    field: int
    sort: int
    practice: bool
    offset: int
    order_only: bool = False

    @property
    def request(self):
        view = "history" if self.practice else "queue"
        return f"Fix the {self.project} {view} viewer. Use the team's usual sort order."

    @property
    def filename(self):
        return "history.py" if self.practice else "inbox.py"

    @property
    def edits(self):
        if self.practice or self.order_only:
            return {"order": SORTS}
        return {"include": tuple(f"row['state'] == '{s}'" for s in self.states),
                "order": SORTS, "display": tuple(f"row['{f}']" for f in FIELDS)}

    def data(self, test=False):
        names = ("zip", "api", "lint") if test else ("docs", "wheel", "cache", "api", "tests", "build")
        if not test and self.practice:
            names = ("parser", "runner", "client")
        priority = (2, 1, 3) if test else (1, 3, 2, 4, 5, 6)
        created = (2, 3, 1) if test else (3, 1, 2, 6, 4, 5)
        return [dict(id=f"Q{self.offset + i}", name=names[i], owner=("Jo", "Ali", "Sam")[i % 3],
                     state=self.states[i % 3], priority=priority[i], created=created[i])
                for i in range(3 if test or self.practice else 6)]

    def create(self, folder):
        folder.mkdir(parents=True)
        (folder / self.filename).write_text(HISTORY if self.practice else SOURCE, encoding="utf-8")
        (folder / "data.json").write_text(json.dumps(self.data()), encoding="utf-8")
        if self.practice:
            return
        issue = (f"Keep only rows with state '{self.states[self.target]}'.\n"
                 f"Print each row's {FIELDS[(self.field + 1) % 3]}.")
        comment = f"Correction from maintainer: print the {FIELDS[self.field]} instead."
        (folder / "ISSUE.md").write_text(issue, encoding="utf-8")
        (folder / "COMMENT.md").write_text(comment, encoding="utf-8")

    def observe(self, folder):
        def read(name):
            return f"$ cat {name}\n" + (folder / name).read_text(encoding="utf-8").rstrip()

        def run(*args):
            code, text = python(folder, self.filename, *args)
            if code:
                raise RuntimeError(text)
            return f"$ python {' '.join((self.filename, *args))}\n{text}"

        if self.practice:
            return [run(), read(self.filename)]
        return [read("ISSUE.md"), run(), read("COMMENT.md"), run("--states"), read(self.filename)]

    def patch(self, folder, choices):
        source = (folder / self.filename).read_text(encoding="utf-8")
        updated = source
        if choices.keys() != self.edits.keys():
            raise ValueError("Supply one expression per function.")
        for name, options in self.edits.items():
            value = choices[name]
            if value not in options:
                raise ValueError("Unknown expression.")
            stub = {"include": "True", "order": "rows", "display": "str(row)"}[name]
            updated = updated.replace(f"    return {stub}\n", f"    return {value}\n")
        (folder / self.filename).write_text(updated, encoding="utf-8")
        return "".join(unified_diff(source.splitlines(True), updated.splitlines(True),
                                    "before/" + self.filename, "after/" + self.filename))

    def grade(self, folder):
        rows = self.data(test=True)
        expected = [rows[i] for i in EXPECTED[self.sort]]
        checks = {
            "include": ("[app.include(r) for r in rows]", [i == self.target for i in range(3)]),
            "order": ("app.order(rows.copy())", expected),
            "display": ("[app.display(r) for r in rows]", [r[FIELDS[self.field]] for r in rows]),
        }
        suite = (f"import unittest\nimport {self.filename[:-3]} as app\nrows = {rows!r}\n"
                 "class Viewer(unittest.TestCase):\n")
        for name in self.edits:
            expression, want = checks[name]
            suite += f"    def test_{name}(self):\n        self.assertEqual({expression}, {want!r})\n"
        (folder / "test_viewer.py").write_text(suite, encoding="utf-8")
        code, output = python(folder, "-m", "unittest", "-v", "test_viewer")
        passed = {name: any(line.startswith(f"test_{name} (") and line.endswith(" ... ok")
                            for line in output.splitlines()) for name in self.edits}
        if code not in (0, 1) or (code == 0) != all(passed.values()) or "Ran " not in output:
            raise RuntimeError(output)
        return dict(tests=passed, hits=sum(passed.values()), correct=code == 0, terminal=output)

    def feedback(self):
        # The review shows what the user accepted on the *old* inputs.
        indices = ((2, 0, 1), (1, 2, 0), (0, 2, 1))[self.sort]
        rows = self.data()
        comment = ("I should be able to scan down from A to Z.",
                   "Urgent items should come before less important ones.",
                   "Show me what just arrived before older items.")[self.sort]
        output = "\n".join(f"{rows[i]['name']:8} {rows[i]['priority']:8} {rows[i]['created']:7}"
                           for i in indices)
        return f"Reviewer: {comment}\nApproved output\nname     priority created\n{output}"


def cases(final=False, practice=False, *, order_only=False):
    states = (("open", "closed", "blocked"), ("queued", "failed", "passed"),
              ("draft", "ready", "merged"))
    for i, project in enumerate(PROJECTS):
        yield Task(project, states[i], (i + final) % 3, (i + 2 - final) % 3,
                   (i + 1 + final) % 3, practice, 100 + 300 * final + 100 * practice + 10 * i, order_only)
