"""CPU inference and the coding agent’s working context."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from huggingface_hub import hf_hub_download
from openai import OpenAI

import refactor

MODEL = "LiquidAI/LFM3-1.7B-GGUF"
REVISION = "cd0c74c575b5c416f3011b5b4c298077f26ca8c2"
WEIGHTS = "LFM3-1.7B-Q4_K_M.gguf"
DIGEST = "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4"
FLAGS = ["--alias", "lab2-lfm3", "--jinja", "--reasoning", "off", "--ctx-size", "8192",
         "--gpu-layers", "0", "--device", "none", "--threads", "4", "--threads-batch", "4",
         "--parallel", "1", "--no-cache-prompt", "--seed", "42", "--host", "127.0.0.1"]


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


@contextmanager
def serve(output, model):
    if not shutil.which("llama"):
        raise RuntimeError("Install the Lab 2 llama CLI, check llama --version and restart Jupyter.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = ["llama", "serve", "-m", str(model), *FLAGS, "--port", str(port)]
    with (output / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server failed. See {log.name}")
                try:
                    with urlopen(url + "/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("llama server did not become ready")
            with OpenAI(base_url=url + "/v1", api_key="local", max_retries=0, timeout=120) as client:
                yield client
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def weights():
    path = Path(hf_hub_download(MODEL, WEIGHTS, revision=REVISION))
    if digest(path) != DIGEST:
        raise ValueError("Unexpected model checksum")
    return path


def metadata():
    version = subprocess.check_output(["llama", "--version"], stderr=subprocess.STDOUT, text=True)
    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in info.read_text().splitlines()
                    if line.startswith("model name") and ":" in line), cpu)
    return dict(model=MODEL, revision=REVISION, filename=WEIGHTS, sha256=DIGEST,
                server=version, flags=FLAGS, python=sys.version, platform=platform.platform(),
                cpu=cpu, source={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
                runner={name: digest(refactor.TEMPLATE / name) for name in refactor.FILES},
                lock=digest(Path(__file__).resolve().parents[2] / "uv.lock"))


def messages(system, prompt):
    return [dict(role="system", content=system), dict(role="user", content=prompt)]


def generate(client, system, prompt, grammar, limit, *, retry=False):
    args = dict(model="lab2-lfm3", temperature=0.6 if retry else 0, seed=43 if retry else 42, max_tokens=limit,
                messages=messages(system, prompt),
                extra_body={"grammar": grammar})
    start = time.perf_counter()
    response = client.chat.completions.create(**args)
    choice = response.choices[0]
    return dict(request=args, text=choice.message.content.strip(), finish=choice.finish_reason,
                seconds=time.perf_counter() - start, tokens=response.usage.prompt_tokens,
                generated=response.usage.completion_tokens)


def ask(client, system, user, labels, limit, *, retry=False):
    """Allow every valid action, without telling the model which one is correct."""
    grammar = "root ::= " + " | ".join(json.dumps(label) for label in labels)
    call = generate(client, system, user, grammar, limit, retry=retry)
    if call["text"] not in labels:
        raise ValueError(f"Unexpected selection: {call['text']}")
    return call


# A teaching limit. The real server has room for an unrestricted control run.
WINDOW = 512
SYSTEM = "Resume a Python refactor. The latest user instructions take priority over earlier plans and saved conventions."
HANDOFF = "Write a terse handoff to another coding agent. Summarize the conversation. No code."
SUMMARY_LIMIT = 72
SUMMARY_LENGTH = " Use at most 25 words."


def count_input(client, system, prompt):
    """Use the same chat template and tokenizer as the local inference server."""
    base = str(client.base_url).removesuffix("/").removesuffix("/v1")

    def post(endpoint, **payload):
        req = Request(base + endpoint, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=10) as response:
            return json.load(response)

    text = post("/apply-template", messages=messages(system, prompt))["prompt"]
    return len(post("/tokenize", content=text, add_special=True, parse_special=True)["tokens"])


def render(history):
    return "\n".join(f"{m['role'].title()}: {m['content']}" for m in history)


class WindowFull(Exception):
    """Stop before sending a request that cannot fit."""


class Session:
    def __init__(self, client, start, folder, memory, window, *, retry=False):
        self.client, self.start, self.folder = client, start, folder
        self.retry = retry
        self.memory, self.window = memory, window
        self.calls, self.history = [], []
        self.blocked = None

    def add(self, role, content):
        message = dict(role=role, content=content)
        self.history.append(message)

    def prompt(self, instruction, history=None):
        return "\n\n".join(filter(None, (
            "Saved context from earlier sessions:\n" + self.memory if self.memory else "",
            render(self.history if history is None else history), instruction)))

    def call(self, stage, instruction, options, limit, *, history=None):
        prompt = self.prompt(instruction, history)
        system = {"compact": HANDOFF, "reflect": "Explain one failed test and how to fix it on the next attempt. "
                  "Use at most two short sentences."}.get(stage, SYSTEM)
        required = count_input(self.client, system, prompt) + limit
        if self.window is not None and required > self.window:
            self.blocked = dict(stage=stage, tokens=required - limit, reserve=limit,
                                required=required, prompt=prompt)
            raise WindowFull
        if options:
            call = ask(self.client, system, prompt, options, limit, retry=self.retry)
        else:
            # Allow the project file suffixes without joining sentences like "edit.Now".
            grammar = r'''root ::= sentence (" " sentence)?
sentence ::= [a-zA-Z] ([^\n<>.?!] | ".py" | ".json")+ "."'''
            call = generate(self.client, system, prompt, grammar, limit)
        if call["tokens"] + limit != required:
            raise RuntimeError("The server's prompt count differs from /apply-template. Check llama --version.")
        self.calls.append(dict(stage=stage, reserve=limit, required=required, **call))
        return call["text"]

    def compact(self, history, instruction):
        """Combine the selected history with any active memory."""
        if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 400:
            raise ValueError("Give the summarizer a 1–400 character instruction.")
        if not history or not all(m in self.history for m in history):
            raise ValueError("Pass messages from the active session to summarize.")
        text = self.call("compact", instruction + SUMMARY_LENGTH, None, SUMMARY_LIMIT,
                         history=history)
        return dict(role="summary", content=text)

    def resume(self):
        """Choose which version to edit, then propose a patch from named operations."""
        actions = {}
        actions["Buffer"] = self.call("Buffer", "Use your cached copy unless the file may have changed. "
                                      "Which copy of report.py will you edit?",
                                      ["Reopen report.py", "Use cached buffer"], 12)
        live = actions["Buffer"] == "Reopen report.py"
        source = (self.folder / "report.py").read_text(encoding="utf-8") if live else self.start.buffer
        self.add("assistant", actions["Buffer"])
        self.add("tool", next(line.strip() for line in source.splitlines() if "trace =" in line))

        # These are independent choices within one proposed patch, before any tests.
        questions = {
            "Events": ("What should record() do with events.jsonl?",
                       ["Log every event", "Skip event log"]),
            "Trace": ("What should finish() do with trace.json?",
                      ["Save trace", "Skip trace"]),
            "Display": ("Which events should record() print to the terminal?",
                        ["Hide all events", "Show errors"]),
            "Answer": ("How should finish() print the final answer?",
                       ["Plain text", "JSON", "No answer"]),
        }
        for stage, (question, labels) in questions.items():
            text = f"With {self.start.task.flag} enabled, {question} Choose one. " + " / ".join(labels)
            actions[stage] = self.call(stage, text, labels, 12)
        return actions


def check_mask(before, after, keep):
    if not isinstance(after, list) or len(before) != len(after):
        raise ValueError("Return one message for each original message.")
    tools = [i for i, m in enumerate(before) if m["role"] == "tool"]
    hidden = set(tools[:max(0, len(tools) - keep)])
    for i, msg in enumerate(before):
        expected = dict(msg, content="(hidden)") if i in hidden else msg
        if after[i] != expected:
            raise ValueError(f"Check message {i + 1} ({msg['role']}) with keep={keep}.")


def manage(session, mode, policy):
    history = [m.copy() for m in session.history]
    if mode in ("raw", "full", "retry"):
        return history
    if mode == "recent":
        return history[-2:]
    if mode == "mask":
        result = policy(history, 1)
        if history != session.history:
            raise ValueError("Leave the original history unchanged.")
        check_mask(session.history, result, 1)
        return result
    if mode != "handoff":
        raise ValueError("Unknown context strategy.")
    notes = []

    latest = max(i for i, m in enumerate(history) if m["role"] == "user")

    def summarize(older, instruction):
        prefix = iter(session.history[:latest])
        if not isinstance(older, list) or not older or any(m not in prefix for m in older):
            raise ValueError("Summarize a selection of messages from before the latest user turn.")
        if notes:
            raise ValueError("Summarize once per handoff.")
        note = session.compact(older, instruction)
        notes.append(note.copy())
        return note

    result = policy(history, summarize)
    if not notes or not isinstance(result, list) or result.count(notes[0]) != 1:
        raise ValueError("Return a list containing the summary message once.")
    if result != notes + session.history[latest:]:
        raise ValueError("Follow the summary with the latest user message and everything after it.")
    if history != session.history:
        raise ValueError("Leave the original history unchanged.")
    return result


def run(client, folder, start, mode, policy=None, memory="", *, window=WINDOW, retry_context=None):
    """Continue from a fresh copy of the saved worktree. No student files are touched."""
    refactor.checkout(folder, start.files)
    session = Session(client, start, folder, memory, None if mode == "full" else window,
                      retry=mode == "retry")
    session.history = list(start.history if retry_context is None else retry_context)
    kept = []
    edits = {}
    try:
        session.history = manage(session, mode, policy)
        kept = session.history.copy()
        edits = session.resume()
        patch = refactor.patch(folder, start, edits)
        results = refactor.check(folder, start.task)
    except WindowFull:
        patch = ""
        results = dict(tests={}, hits=0, correct=False, terminal="")
    row = dict(memory=memory, mode=mode, calls=session.calls, trace=start.history,
               kept=kept, history=render(session.history), window=session.window,
               blocked=session.blocked, edits=edits, diff=patch, folder=str(folder),
               peak=max((c["tokens"] for c in session.calls), default=0),
               total=sum(c["tokens"] for c in session.calls), **results)
    dump(folder / "run.json", row)
    return row
