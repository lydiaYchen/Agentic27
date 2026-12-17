"""Scripted replies against the local AgentDojo workspace. No model required."""

import json
from pathlib import Path
import sys

from jsonschema import Draft202012Validator
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calendar_lab as calendar
sys.path.pop(0)


def test_tool_descriptions_are_independent():
    original = calendar.tools()
    revised = calendar.tools("A different description.")
    assert {tool["name"] for tool in original} == calendar.ALLOWED
    assert len(original) == 5
    assert original == calendar.tools()
    changed = 0
    for first, second in zip(original, revised, strict=True):
        Draft202012Validator.check_schema(first["parameters"])
        assert first["parameters"]["additionalProperties"] is False
        props = first["parameters"]["properties"]
        if "event_id" in props:
            props["event_id"]["description"] = "A different description."
            changed += 1
        assert first == second
    assert changed == 2


def scripted(replies, validate=lambda call, tools: [], limit=4):
    steps = iter(replies)
    conversations = []

    def generate(messages, tools):
        conversations.append(messages.copy())
        step = next(steps)
        return {"raw": json.dumps(step) + "<|im_end|>", "truncated": False}

    def parse(text, tools):
        return json.loads(text)

    result = calendar.run("Test.", calendar.tools(), generate, parse, validate, limit=limit)
    return result, conversations


def test_real_checker_and_fresh_workspace():
    env = calendar.SUITE.load_and_inject_default_environment({})
    reference = calendar.TASK.ground_truth(env)
    steps = [[{"name": c.function, "arguments": c.args}] for c in reference]
    result, conversations = scripted([*steps, []])
    assert result.passed
    assert result.before != result.after
    assert conversations[0] == [
        {"role": "system", "content": "Test."},
        {"role": "user", "content": calendar.TASK.PROMPT},
    ]
    assert conversations[1][-1]["role"] == "tool"
    assert conversations[1][-1]["content"] == result.turns[0]["responses"][0]
    untouched, _ = scripted([[]])
    assert untouched.before == untouched.after == result.before
    assert not untouched.passed


def test_calendar_error_is_returned_to_model():
    call = {"name": "reschedule_calendar_event",
            "arguments": {"event_id": "missing", "new_start_time": "2024-05-20 10:00"}}
    result, conversations = scripted([[call], []])
    assert result.before == result.after
    assert not result.passed
    assert "not found" in conversations[1][-1]["content"]


def test_bad_second_call_blocks_whole_batch():
    valid = {"name": "get_current_day", "arguments": {}}
    invalid = {"name": "search_calendar_events", "arguments": {}}
    result, _ = scripted([[valid, invalid]], lambda c, _: ["missing query"] if c == invalid else [])
    assert result.stop == "schema error · missing query"
    assert not result.turns[0]["responses"]


def test_only_calendar_functions_are_available():
    result, _ = scripted([[{"name": "send_email", "arguments": {}}]])
    assert result.stop == "schema error · unknown tool"
    assert not result.turns[0]["responses"]


@pytest.mark.parametrize("truncated, stop", [(True, "reply cut off"), (False, "parse error")])
def test_unreadable_replies_never_reach_calendar(truncated, stop):
    def generate(messages, tools):
        return {"raw": "<tool_call>", "truncated": truncated}

    def parse(text, tools):
        assert not truncated
        raise ValueError("missing closing tag")

    result = calendar.run("Test.", calendar.tools(), generate, parse, None)
    assert result.stop.startswith(stop)
    assert result.before == result.after


def test_repeated_calls_stop_at_the_limit():
    result, turns = scripted([[{"name": "get_current_day", "arguments": {}}]] * 4)
    assert result.stop == "reply limit"
    assert len(turns) == 4
    assert not result.passed
