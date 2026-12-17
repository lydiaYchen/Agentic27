"""A small, inspectable store for the lab. Never reads the user's real Hermes files."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from coding_agent import dump

BUDGET = 360
CONVENTION = "A maintainer correction overrides the original issue."


@dataclass(frozen=True)
class Example:
    project: str
    request: str
    trace: str
    correct: bool
    feedback: str


@dataclass(frozen=True)
class Memory:
    key: str
    evidence: str
    note: str
    revision: int = 2  # The three new reviews update the first set of preferences.


@dataclass(frozen=True)
class Snapshot:
    user: str
    memory: str

    def render(self):
        return "\n".join(filter(None, (self.user, self.memory)))


class Book:
    """Small editable Markdown files. Each entry occupies one line."""

    def __init__(self, folder):
        self.path = Path(folder)

    def _read(self, section):
        if section not in ("USER", "MEMORY"):
            raise ValueError("Choose USER or MEMORY.")
        file = self.path / f"{section}.md"
        if not file.exists():
            return {}
        return dict(line.split(": ", 1) for line in file.read_text(encoding="utf-8").splitlines())

    def put(self, section, key, text):
        entries = self._read(section)
        if not all(isinstance(x, str) and x.strip() and len(x.splitlines()) == 1
                   for x in (key, text)) or ":" in key:
            raise ValueError("Use a one-line key without a colon and one nonempty line of text.")
        entries[key.strip()] = text.strip()
        self._write(section, entries)

    def remove(self, section, key):
        entries = self._read(section)
        entries.pop(key, None)
        self._write(section, entries)

    def _write(self, section, entries):
        text = "\n".join(f"{key}: {value}" for key, value in entries.items())
        (self.path / f"{section}.md").write_text(text, encoding="utf-8")

    def snapshot(self):
        def load(section):
            return (self.path / f"{section}.md").read_text(encoding="utf-8")
        return Snapshot(load("USER"), load("MEMORY"))

    def _archive(self):
        return json.loads((self.path / "sessions.json").read_text(encoding="utf-8"))

    def search(self, query):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Pass a nonempty search string.")
        return [Memory(**r["item"]) for r in self._archive()
                if query.casefold() in r["review"]["request"].casefold()]


def prior_session(key, revision, request, note):
    """A short imported record from before this lab's three reviews."""
    return dict(review={"request": request}, item=asdict(Memory(key, request, note, revision)))


def save(folder, reviews, items, remember):
    """Archive full reviews and notes separately from the two small editable files."""
    folder.mkdir(parents=True)
    book = Book(folder)
    by_key = {r.project: r for r in reviews}
    previous = [
        prior_session("Issues", 1, "Update the Issues viewer.", "Group issues by owner."),
        prior_session("Builds", 1, "Update the Builds viewer.", "Show failed builds first."),
        prior_session("Reviews", 1, "Update the Reviews viewer.", "Show drafts last."),
    ]
    dashboard = prior_session("Dashboard", 4, "Compare Issues, Builds and Reviews on one page.",
                              "Summarize each project in one line.")
    current = [dict(review=asdict(by_key[m.key]), item=asdict(m)) for m in items]
    dump(folder / "sessions.json", previous + current + [dashboard])
    book.put("USER", "Old viewer", "Print the entire row.")
    book.put("USER", "Issues", previous[0]["item"]["note"])
    book.put("MEMORY", "Corrections", CONVENTION)
    book.put("MEMORY", "Yesterday", "The build is red.")
    remember(items, book)
    user = book._read("USER")
    generated = {m.key: m.note for m in items}
    if len(user) != 2 or any(generated.get(k) != v for k, v in user.items()):
        raise ValueError("Keep exactly two generated project preferences in USER with their original keys.")
    if book._read("MEMORY") != {"Corrections": CONVENTION}:
        raise ValueError("Keep the lasting file convention in MEMORY. Remove the temporary entry.")
    missing = next(m for m in items if m.key not in user)
    size = len(book.snapshot().render() + f"\n{missing.key}: {missing.note}")
    if size > BUDGET:
        raise ValueError(f"Recalling {missing.key} would use {size}/{BUDGET} characters. "
                         "Ask for shorter notes, rebuild them and run storage again.")
    return book


def plan(book, projects, recall):
    """Freeze one snapshot. Validate all decisions before running the first patch."""
    snapshot = book.snapshot()
    planned = {}
    archived = [Memory(**r["item"]) for r in book._archive()]
    for project in projects:
        hit = recall(project, snapshot, book.search)
        if hit is not None and hit not in archived:
            raise ValueError("Return one Memory from search, or None.")
        extra = f"{hit.key}: {hit.note}" if hit else ""
        text = "\n".join(filter(None, (snapshot.render(), extra)))
        if len(text) > BUDGET:
            raise ValueError(f"{project} uses {len(text)}/{BUDGET} characters including recall. "
                             "Check for duplicate recall or rebuild shorter notes and rerun storage.")
        planned[project] = text
    return planned
