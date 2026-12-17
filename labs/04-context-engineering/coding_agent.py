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
from urllib.request import urlopen

from huggingface_hub import hf_hub_download
from openai import OpenAI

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
                lock=digest(Path(__file__).resolve().parents[2] / "uv.lock"))


def generate(client, system, prompt, grammar, limit):
    args = dict(model="lab2-lfm3", temperature=0, seed=42, max_tokens=limit,
                messages=[dict(role="system", content=system), dict(role="user", content=prompt)],
                extra_body={"grammar": grammar})
    start = time.perf_counter()
    response = client.chat.completions.create(**args)
    choice = response.choices[0]
    return dict(request=args, text=choice.message.content.strip(), finish=choice.finish_reason,
                seconds=time.perf_counter() - start, tokens=response.usage.prompt_tokens,
                generated=response.usage.completion_tokens)


def ask(client, system, user, labels, limit):
    """Allow every valid action, without telling the model which one is correct."""
    grammar = "root ::= " + " | ".join(json.dumps(label) for label in labels)
    call = generate(client, system, user, grammar, limit)
    if call["text"] not in labels:
        raise ValueError(f"Unexpected selection: {call['text']}")
    return call


def run(client, folder, task, memory="", policy=None, *, limited=False):
    """Read the terminal log, choose the patch, then test the saved file once."""
    if limited and not callable(policy):
        raise ValueError("Pass your compaction policy for this run.")
    task.create(folder)
    system = "You are maintaining a Python command line tool."
    calls, events = [], []
    history = ""

    def prompt(instruction):
        return f"{task.request}\n\n{history}\n\n{memory}\n{instruction}"

    def summarize():
        lines = [line for line in history.splitlines() if not line.startswith("$ ")]
        numbered = "\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))
        pairs = [f"{i} {j}" for i in range(1, len(lines)) for j in range(i + 1, len(lines) + 1)]
        request = (f"{task.request}\n{memory}\n{numbered}\n"
                   "Keep the two current requirements needed to patch the code. "
                   "Ignore obsolete instructions and sample data. Return two line numbers in increasing order.")
        call = ask(client, system, request, pairs, 10)
        calls.append(dict(stage="compact", **call))
        return "\n".join(lines[int(i) - 1] for i in call["text"].split())

    observations = task.observe(folder)
    for i, observation in enumerate(observations, 1):
        history = "\n".join(filter(None, [history, observation]))
        if i == len(observations) or policy is None:
            continue
        before = history
        forced = limited and i == 4 and not any(e["compact"] for e in events)
        asked = False

        def decide(rubric):
            nonlocal asked
            if i % 2:
                raise ValueError("Only call decide after commands 2 and 4.")
            if asked:
                raise ValueError("Call decide at most once per checkpoint.")
            if not isinstance(rubric, str) or not 1 <= len(rubric.strip()) <= 400:
                raise ValueError("Give decide a rubric of 1–400 characters.")
            asked = True
            call = ask(client, system, prompt(rubric + "\nAnswer COMPACT or CONTINUE."),
                       ["COMPACT", "CONTINUE"], 10)
            calls.append(dict(stage="decide", **call))
            return call["text"] == "COMPACT"

        compress = forced or policy(i, before, decide)
        if type(compress) is not bool:
            raise ValueError("Your compaction policy must return True or False.")
        if compress and i % 2:
            raise ValueError("Only compact after commands 2 and 4.")
        if compress:
            history = summarize()
        events.append(dict(after=i, before=before, compact=compress, forced=forced, kept=history))

    edits = {}
    for name, options in task.edits.items():
        instruction = (f"Replace the return expression in {name} using the latest requirements. "
                       f"Choose one Python expression:\n" + "\n".join(options))
        call = ask(client, system, prompt(instruction), options, 32)
        calls.append(dict(stage=name, **call))
        edits[name] = call["text"]
    diff = task.patch(folder, edits)
    row = dict(project=task.project, memory=memory, events=events, calls=calls, diff=diff,
               history=history, peak=max(c["tokens"] for c in calls),
               total=sum(c["tokens"] for c in calls), **task.grade(folder))
    dump(folder / "run.json", row)
    return row
