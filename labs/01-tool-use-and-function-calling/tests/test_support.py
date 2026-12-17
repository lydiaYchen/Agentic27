import pytest
from jsonschema import Draft202012Validator


def marked(text):
    return "<tool_call>\n" + text + "\n</tool_call>"


def test_parser_preserves_arguments_and_dotted_names(support):
    text = marked("""<function=math.f>
<parameter=x>
-2
</parameter>
<parameter=tags>
["a"]
</parameter>
<parameter=enabled>
true
</parameter>
</function>""")
    assert support.parse_tool_calls(text) == [
        {"name": "math.f", "arguments": {"x": -2, "tags": ["a"], "enabled": True}}
    ]


def test_no_call_is_not_a_parse_error(support):
    assert support.parse_tool_calls("No suitable tool.") == []
    assert support.parse_tool_calls("f(x=1)") == []


def test_multiple_calls_preserve_order_and_nested_values(support):
    text = "I will check. " + marked(
        "<function=weather><parameter=city>Zurich</parameter></function>"
    ) + marked(
        '<function=catalog.search><parameter=filters>{"tags": ["a", "b"], "limit": 2}'
        '</parameter><parameter=cursor>null</parameter></function>'
    ) + "<|im_end|>"
    assert support.parse_tool_calls(text) == [
        {"name": "weather", "arguments": {"city": "Zurich"}},
        {"name": "catalog.search", "arguments": {
            "filters": {"tags": ["a", "b"], "limit": 2}, "cursor": None,
        }},
    ]


def test_zero_argument_call(support):
    assert support.parse_tool_calls(marked("<function=clock.now></function>")) == [
        {"name": "clock.now", "arguments": {}},
    ]


@pytest.mark.parametrize("value", ["123", "true", "null", "  room  ", "f()", ""])
def test_string_parameters_follow_the_schema(support, value):
    tools = [{"name": "f", "parameters": {"properties": {"key": {"type": "string"}}}}]
    text = marked(f"<function=f><parameter=key>\n{value}\n</parameter></function>")
    assert support.parse_tool_calls(text, tools)[0]["arguments"] == {"key": value}


@pytest.mark.parametrize("body", [
    "", "f(x=1)", "<function=f>", "<function=f>text</function>",
    "<function=f><parameter=x>1</parameter><parameter=x>2</parameter></function>",
    "<function=f><parameter=x>2</function>",
    "<function=f><parameter=x><parameter=y>2</parameter></function>",
    "<function=f></function><function=g></function>",
    "<function=f><parameter=x>1e999</parameter></function>",
])
def test_invalid_call(support, body):
    with pytest.raises(ValueError):
        support.parse_tool_calls(marked(body))


@pytest.mark.parametrize("text", [
    "<tool_call><function=f></function>",
    "<function=f></function></tool_call>",
    "</tool_call><tool_call><function=f></function>",
    "<tool_call>" + marked("<function=f></function>"),
    marked("<function=f></function>") + "</tool_call>",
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


def test_one_function_keeps_undeclared_parameters_for_validation(support):
    schemas = {"route": {"station": {"type": "string"}}}
    body = ("<function=route><parameter=station>123</parameter>"
            "<parameter=extra>123</parameter></function>")
    assert support._parse_call(body, schemas) == {
        "name": "route", "arguments": {"station": "123", "extra": 123},
    }
    with pytest.raises(ValueError):
        support._parse_call(body.replace("extra", "station"), schemas)


def test_types_belong_to_the_function_and_prose_is_ignored(support):
    tools = [{"name": "lookup", "parameters": {"properties": {"id": {"type": "string"}}}}]
    lookup = marked("<function=lookup><parameter=id>123</parameter></function>")
    other = lookup.replace("lookup", "other")
    assert support.parse_tool_calls("First " + lookup + " then " + other, tools) == [
        {"name": "lookup", "arguments": {"id": "123"}},
        {"name": "other", "arguments": {"id": 123}},
    ]


def test_partial_success_does_not_hide_a_malformed_second_call(support):
    clock = marked("<function=clock.now></function>")
    for broken in [clock.removesuffix("</tool_call>"), marked("oops"), clock + "</tool_call>"]:
        with pytest.raises(ValueError):
            support.parse_tool_calls(clock + " then " + broken)
