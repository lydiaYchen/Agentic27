"""Lab 2: complete the numbered exercises, following lab.ipynb."""
import json
from jsonschema import validate, ValidationError
from ddgs import DDGS
from ddgs.exceptions import DDGSException
import trafilatura
from lab_support import (
    SYSTEM, SHELL_TOOL, run_shell, shell, workspace_path, read_text_file,
    cancel_calls,
)


# Exercise 1; update this same function in Exercise 5.
def execute_call(call, workspace):
    # Check the tool name, decode and validate arguments, then run shell.
    raise NotImplementedError("Exercise 1")


# Exercise 2: fill the two gaps in this loop.
# Exercise 6: add steering at the marked point. Keep using this same loop.
def agent_loop(task, ask_fn, execute_fn, workspace, max_steps=8, steer_fn=None):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": task}]

    # Supplied: keep the saved result consistent across stopping conditions.
    def result(status, count, answer=None):
        return {"status": status, "answer": answer,
                "messages": messages, "model_calls": count}

    # Supplied: cap requests and never execute a truncated response.
    for step in range(max_steps):
        message, finish_reason = ask_fn(messages)
        messages.append(message)
        if finish_reason == "length":
            return result("truncated", step + 1)
        calls = message.get("tool_calls") or []
        if not calls:
            if finish_reason != "stop":
                return result("unexpected_finish", step + 1)
            # Exercise 2a: return the answer with result("finished", ...).
            raise NotImplementedError("Exercise 2a")

        # Nothing to do here until Exercise 6: steer_fn is None by default.
        if steer_fn is not None:
            direction = steer_fn(message).strip()
            if direction:
                # Exercise 6: cancel_calls(messages, calls, reason), then stop or redirect.
                raise NotImplementedError("Exercise 6")

        for call in calls:
            # Exercise 2b: execute_fn(call, workspace), then append its tool result.
            raise NotImplementedError("Exercise 2b")
    return result("step_limit", max_steps)


# Exercise 3: wrap the existing call with error feedback.
def execute_with_feedback(call, workspace, execute_fn=execute_call):
    # This works before Exercise 3, but errors still reach the terminal.
    return execute_fn(call, workspace)


# Supplied file tool; read this before implementing the other two.
def list_files(workspace, path="."):
    directory = workspace_path(workspace, path)
    return {"entries": [
        {"name": p.name, "kind": "directory" if p.is_dir() else "file"}
        for p in sorted(directory.iterdir(), key=lambda p: p.name)]}


# Exercise 4: implement these two file tools.
def read_file(workspace, path):
    # Use workspace_path and the supplied read_text_file helper.
    raise NotImplementedError("Exercise 4: read_file")


def write_file(workspace, path, content):
    # Resolve the path, write UTF-8 text, and return path/characters_written.
    raise NotImplementedError("Exercise 4: write_file")


# Extra exercise: web tools. They ignore workspace but keep the same signature.
def web_search(workspace, query, max_results=5):
    # Call DDGS().text with safesearch="on"; return title, url (href), and snippet (body) for each result.
    # Raise ValueError if the search fails with DDGSException.
    raise NotImplementedError("Extra exercise: web_search")


def fetch_page(workspace, url):
    # Use trafilatura.fetch_url and trafilatura.extract; raise ValueError if either returns None.
    # Return url, content clipped to 4000 characters, and truncated.
    raise NotImplementedError("Extra exercise: fetch_page")
