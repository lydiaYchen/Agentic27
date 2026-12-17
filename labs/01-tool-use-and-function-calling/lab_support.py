"""Student helper for Lab 1. Complete _parse_call and parse_tool_calls."""

import hashlib
import json
from pathlib import Path
import random
import re
from urllib.request import urlopen


BFCL_REVISION = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
BFCL_BASE = (
    "https://raw.githubusercontent.com/ShishirPatil/gorilla/"
    f"{BFCL_REVISION}/berkeley-function-call-leaderboard/bfcl_eval/data"
)
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
_FUNCTION = re.compile(r"\s*<function=([\w.-]+)>(.*?)</function>\s*", re.DOTALL)
_PARAMETER = re.compile(r"\s*<parameter=([\w.-]+)>(.*?)</parameter>", re.DOTALL)


def _parameters(block):
    """Yield (name, text) pairs in order, including repeated names."""
    position = 0
    while block[position:].strip():
        match = _PARAMETER.match(block, position)
        if not match:
            raise ValueError("Expected a complete parameter")
        key, text = match.groups()
        if re.search(r"</?(?:function|parameter)(?:=|>)", text):
            raise ValueError("Unexpected nested tag")
        # Remove only the template's newlines. Spaces can be part of the value.
        yield key, text.removeprefix("\n").removesuffix("\n")
        position = match.end()


def _json_or_text(text):
    """Decode JSON when possible. Leave other text for later schema checks."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return text
    json.dumps(value, allow_nan=False)  # Reject non-finite numbers.
    return value


def _parse_call(body, schemas):
    """Exercise 2a. Parse one function inside an outer tool-call block."""
    # _FUNCTION.fullmatch(body) matches a whole function. Its two groups
    # are the name and the block to pass to _parameters.
    raise NotImplementedError("Exercise 2a: parse a function and its arguments")


def parse_tool_calls(text, tools=()):
    """Exercise 2b. Return all calls in order or raise ValueError on a broken reply."""
    schemas = {tool["name"]: tool["parameters"].get("properties", {}) for tool in tools}
    # CALL_START and CALL_END are the outer markers. Treat model output as data.
    raise NotImplementedError("Exercise 2b: read a complete reply")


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
