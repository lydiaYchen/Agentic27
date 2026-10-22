"""Student helper for Lab 1. Complete the two TODOs in _parse_call."""

import ast
import hashlib
import json
from pathlib import Path
import random
from urllib.request import urlopen


BFCL_REVISION = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
BFCL_BASE = (
    "https://raw.githubusercontent.com/ShishirPatil/gorilla/"
    f"{BFCL_REVISION}/berkeley-function-call-leaderboard/bfcl_eval/data"
)
CALL_START = "<|tool_call_start|>"
CALL_END = "<|tool_call_end|>"


def _function_name(node):
    """Read a simple or dotted name without importing or executing anything."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.insert(0, node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        raise ValueError("Unsupported function name")
    parts.insert(0, node.id)
    return ".".join(parts)


def _check_json_value(value):
    """Reject literals that cannot represent JSON arguments (e.g. sets)."""
    if value is None or type(value) in (str, int, float, bool):
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _check_json_value(item)
        return
    raise ValueError("Arguments must contain JSON-compatible values")


def _parse_call(node):
    """Exercise 2: turn one AST call into {"name": str, "arguments": dict}.

    Accept named arguments with literal, JSON-compatible values only.
    Raise ValueError for unsupported expressions. Never execute the call.
    """
    if not isinstance(node, ast.Call):
        raise ValueError("Expected a function call")
    if node.args:
        raise ValueError("Only named arguments are supported")

    # TODO 1: set name using _function_name(node.func).
    raise NotImplementedError("Exercise 2: extract the function name")

    arguments = {}
    for kw in node.keywords:
        if kw.arg is None:
            raise ValueError("Keyword unpacking is not supported")
        if kw.arg in arguments:
            raise ValueError("Duplicate argument name")
        # TODO 2: store ast.literal_eval(kw.value) under the key kw.arg.
        raise NotImplementedError("Exercise 2: extract the keyword arguments")

    # Supplied checks: keep these after constructing name and arguments.
    _check_json_value(arguments)
    json.dumps(arguments, allow_nan=False)
    return {"name": name, "arguments": arguments}


def parse_tool_calls(text):
    """Read LFM's marked Python call list into name/arguments dictionaries.

    No markers means no *protocol-recognized* call. Unmarked Python-looking
    text is just text. Malformed marked output raises ValueError.
    """
    if CALL_START not in text and CALL_END not in text:
        return []
    if text.count(CALL_START) != 1 or text.count(CALL_END) != 1:
        raise ValueError("Expected one complete tool-call block")
    start = text.index(CALL_START) + len(CALL_START)
    end = text.index(CALL_END)
    if end < start:
        raise ValueError("Tool-call markers are reversed")
    try:
        tree = ast.parse(text[start:end].strip(), mode="eval").body
        if not isinstance(tree, ast.List):
            raise ValueError("Expected a list of calls")
        return [_parse_call(node) for node in tree.elts]
    except (SyntaxError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot parse tool call: {exc}") from exc


def normalize_schema(schema):
    """Convert the Python-type vocabulary used by this BFCL subset."""
    aliases = {"dict": "object", "float": "number", "int": "integer",
               "bool": "boolean", "str": "string", "list": "array"}
    result = dict(schema)
    if "type" in result:
        result["type"] = aliases.get(result["type"], result["type"])
    if result.get("type") == "object":
        result["properties"] = {
            key: normalize_schema(value)
            for key, value in result.get("properties", {}).items()
        }
        # Course convention: undeclared arguments are errors.
        result["additionalProperties"] = False
    if "items" in result:
        result["items"] = normalize_schema(result["items"])
    return result


def load_bfcl_sample(cache_dir, per_category=8):
    """Fixed short single-turn sample; gold labels are never part of prompts."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"revision": BFCL_REVISION, "seed": 42, "files": {}}

    def read(relative):
        path = cache_dir / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(f"{BFCL_BASE}/{relative}", timeout=60) as response:
                path.write_bytes(response.read())
        data = path.read_bytes()
        manifest["files"][relative] = hashlib.sha256(data).hexdigest()
        return [json.loads(line) for line in data.splitlines() if line.strip()]

    cases = []
    for category in ("simple_python", "multiple", "irrelevance"):
        filename = f"BFCL_v4_{category}.json"
        rows = read(filename)
        answers = (
            {} if category == "irrelevance" else
            {row["id"]: row["ground_truth"] for row in read("possible_answer/" + filename)}
        )
        # Restrict size, not model difficulty or observed performance.
        eligible = [
            row for row in rows
            if len(row["question"]) == 1
            and len(json.dumps(row, ensure_ascii=False)) <= 2200
        ]
        selected = random.Random(42).sample(eligible, per_category)
        for row in selected:
            tools = [
                {**tool, "parameters": normalize_schema(tool["parameters"])}
                for tool in row["function"]
            ]
            cases.append({
                "id": row["id"], "category": category,
                "messages": row["question"][0], "tools": tools,
                "ground_truth": answers.get(row["id"], []),
            })
    manifest["selected_ids"] = [case["id"] for case in cases]
    (cache_dir / "sample_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return cases


def matches_reference(call, ground_truth):
    """Teaching matcher: exact values against BFCL's acceptable alternatives.

    BFCL uses an empty string in alternatives to permit argument omission.
    This intentionally omits the official evaluator's string normalization and
    language-specific rules. Use only after schema validation.
    """
    for alternative in ground_truth:
        if call["name"] not in alternative:
            continue
        expected = alternative[call["name"]]
        actual = call["arguments"]
        if set(actual) - set(expected):
            continue
        if all(
            (actual[key] in allowed if key in actual else "" in allowed)
            for key, allowed in expected.items()
        ):
            return True
    return False
