"""Student helper for Lab 1. Complete _parse_call and parse_tool_calls."""

import json
import re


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
