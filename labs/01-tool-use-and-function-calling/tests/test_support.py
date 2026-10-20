import pytest
from jsonschema import Draft202012Validator


def marked(text):
    return "<|tool_call_start|>" + text + "<|tool_call_end|>"


def test_parser_preserves_arguments_and_dotted_names(support):
    assert support.parse_tool_calls(marked("[math.f(x=-2, tags=['a'], enabled=True)]")) == [
        {"name": "math.f", "arguments": {"x": -2, "tags": ["a"], "enabled": True}}
    ]


def test_no_call_is_not_a_parse_error(support):
    assert support.parse_tool_calls("No suitable tool.") == []
    assert support.parse_tool_calls("f(x=1)") == []
    assert support.parse_tool_calls(marked("[]")) == []


def test_multiple_calls_preserve_order_and_nested_values(support):
    text = "I will check. " + marked(
        "[weather(city='Zurich'), catalog.search(filters={'tags': ['a', 'b'], 'limit': 2}, cursor=None)]"
    ) + " Please wait."
    assert support.parse_tool_calls(text) == [
        {"name": "weather", "arguments": {"city": "Zurich"}},
        {"name": "catalog.search", "arguments": {
            "filters": {"tags": ["a", "b"], "limit": 2}, "cursor": None,
        }},
    ]


def test_zero_argument_call(support):
    assert support.parse_tool_calls(marked("[clock.now()]")) == [
        {"name": "clock.now", "arguments": {}},
    ]


@pytest.mark.parametrize("text", [
    "[f(x=__import__('os').getcwd())]", "[f(1)]", "[f(**{'x': 1})]",
    "[f(x=1, x=2)]", "[f(x={1, 2})]", "[f(x=(1, 2))]", "f(x=1)",
    "[f(x=1+2)]", "[f(x=other)]", "[42]", "[factory()(x=1)]",
    "[f(x={1: 'value'})]", "[f(x=1e999)]", "[f(x=)]",
])
def test_parser_rejects_unsupported_expressions(support, text):
    with pytest.raises(ValueError):
        support.parse_tool_calls(marked(text))


@pytest.mark.parametrize("text", [
    "<|tool_call_start|>[f(x=1)]",
    "[f(x=1)]<|tool_call_end|>",
    "<|tool_call_end|><|tool_call_start|>[f(x=1)]",
    marked("[f(x=1)]") + marked("[g()]"),
])
def test_incomplete_or_ambiguous_markers_are_not_abstentions(support, text):
    with pytest.raises(ValueError):
        support.parse_tool_calls(text)


def test_normalization_and_extra_argument_rule(support):
    schema = support.normalize_schema({
        "type": "dict", "properties": {"x": {"type": "float"}}, "required": ["x"]
    })
    validator = Draft202012Validator(schema)
    assert validator.is_valid({"x": 2.5})
    assert not validator.is_valid({"x": "2.5"})
    assert not validator.is_valid({"x": 2.5, "y": 3})


def test_optional_reference_values(support):
    gold = [{"f": {"x": [2], "unit": ["", "cm"]}}]
    assert support.matches_reference({"name": "f", "arguments": {"x": 2}}, gold)
    assert support.matches_reference({"name": "f", "arguments": {"x": 2, "unit": "cm"}}, gold)
    assert not support.matches_reference({"name": "f", "arguments": {"x": 3}}, gold)
    assert not support.matches_reference({"name": "g", "arguments": {"x": 2}}, gold)
