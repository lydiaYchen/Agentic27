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


# Exercise 2: write the request loop. Extend this loop in Exercise 6.
def agent_loop(task, ask_fn, execute_fn, workspace, max_steps=8, steer_fn=None):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": task}]

    # Supplied: keep the saved result consistent across stopping conditions.
    def result(status, count, answer=None):
        return {"status": status, "answer": answer,
                "messages": messages, "model_calls": count}

    # Leave this guard in place until you implement steering in Exercise 6.
    if steer_fn is not None:
        raise NotImplementedError("Exercise 6: review a batch before execution")

    # Exercise 2: ask_fn(messages) returns (message, finish_reason).
    # Never execute a truncated reply. Test the loop before running live tasks.
    raise NotImplementedError("Exercise 2: run the agent loop")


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
