"""A small, inspectable store for the lab. Never reads the user's real Hermes files."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from coding_agent import dump

BUDGET = 240
AREAS = ("Events", "Trace")


@dataclass(frozen=True)
class Memory:
    key: str
    evidence: str
    note: str
    revision: int = 2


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
                   for x in (key, text)) or ":" in key or any("\n" in x or "\r" in x for x in (key, text)):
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
                if query.casefold() in r["request"].casefold()]


def candidates():
    """The maintainer confirms which observations apply beyond this particular run."""
    return (
        Memory("Events", "Project convention", "Record every event regardless of display mode."),
        Memory("Mode", "This request only", "Print the answer as plain text."),
        Memory("Editing", "User preference", "Reopen files before editing to preserve my changes."),
        Memory("Trace", "Project convention", "Always save the final result in trace.json."),
    )


def save(folder, attempt, reflection, remember):
    """Archive the episode separately from the small active memory."""
    folder.mkdir(parents=True)
    book = Book(folder)
    items = candidates()
    old = [Memory("Events", "Prototype", "Disable event logging in quiet mode.", 1),
           Memory("Trace", "Prototype", "Only save a trace in debug mode.", 1)]
    other = Memory("Website", "Documentation", "Show screenshots of the logs.", 5)
    archive = [dict(request=f"{item.key} during prototyping", item=asdict(item)) for item in old]
    archive += [dict(request=f"{item.key} during the quiet refactor", item=asdict(item),
                     attempt=attempt, reflection=reflection) for item in items]
    archive.append(dict(request="Examples of Events and Trace for our website", item=asdict(other)))
    dump(folder / "sessions.json", archive)
    book.put("USER", "Today", "Use plain text for this run.")
    book.put("MEMORY", "Events", old[0].note)
    book.put("MEMORY", "Status", "The runner still crashes on startup.")
    remember(items, book)
    current = {item.key: item.note for item in items}
    if book._read("USER") != {"Editing": current["Editing"]}:
        raise ValueError("Keep the current editing preference in USER. Drop the temporary instruction.")
    active = book._read("MEMORY")
    if len(active) != 1 or any(k not in AREAS or v != current[k] for k, v in active.items()):
        raise ValueError("Keep one current project convention in MEMORY, using its original key and note.")
    return book


def plan(book, recall):
    """Freeze active entries once. At most one convention can come from the archive."""
    snapshot = book.snapshot()
    hits = []
    for area in AREAS:
        hit = recall(area, snapshot, book.search)
        if hit is not None:
            if hit not in book.search(area) or hit.key != area:
                raise ValueError("Return a matching Memory from search, or None.")
            hits.append(hit)
    if len(hits) > 1:
        raise ValueError("Recall at most one extra convention across the whole session.")
    extra = f"{hits[0].key}: {hits[0].note}" if hits else ""
    text = "\n".join(filter(None, (snapshot.render(), extra)))
    if len(text) > BUDGET:
        raise ValueError(f"Using {len(text)}/{BUDGET} characters. Shorten the stored context.")
    return text
