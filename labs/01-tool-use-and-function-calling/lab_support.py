"""Student helper for Lab 1. Complete the two TODOs in _parse_call."""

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


def _decode_value(text, schema):
    """LFM3 writes strings without quotes and other values as JSON."""
    # Remove the template's framing newlines, retaining spaces in string values.
    text = text.removeprefix("\n").removesuffix("\n")
    if schema.get("type") == "string":
        return text
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        # Plain text remains text. The schema validator checks its type later.
        return text
    json.dumps(value, allow_nan=False)
    return value


def _parse_call(body, schemas):
    """Exercise 2. Convert one tagged function into a name and arguments."""
    function = _FUNCTION.fullmatch(body)
    if not function:
        raise ValueError("Expected one complete function")
    # TODO 1: extract the name and parameter block from function.groups().
    raise NotImplementedError("Exercise 2: extract the function name and body")

    properties = schemas.get(name, {})
    arguments = {}
    position = 0
    while parameters[position:].strip():
        match = _PARAMETER.match(parameters, position)
        if not match:
            raise ValueError("Expected a complete parameter")
        key, text = match.groups()
        if key in arguments:
            raise ValueError("Duplicate parameter")
        if re.search(r"</?(?:function|parameter)(?:=|>)", text):
            raise ValueError("Unexpected nested tag")
        # TODO 2: decode text with _decode_value and store it under key.
        raise NotImplementedError("Exercise 2: extract the parameter value")
        position = match.end()
    return {"name": name, "arguments": arguments}


def parse_tool_calls(text, tools=()):
    """Read one LFM3 block per call in order. Never execute model output."""
    schemas = {tool["name"]: tool["parameters"].get("properties", {}) for tool in tools}
    calls = []
    parts = text.split(CALL_START)
    if CALL_END in parts[0]:
        raise ValueError("Unexpected closing tool tag")
    for part in parts[1:]:
        if part.count(CALL_END) != 1:
            raise ValueError("Expected one complete tool-call block")
        body, _ = part.split(CALL_END)
        calls.append(_parse_call(body, schemas))
    return calls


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
