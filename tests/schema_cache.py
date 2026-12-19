"""Only successful definitions may be reused. Arguments are always validated."""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_api import check_tool_schema, Draft202012Validator, SchemaError, parse_call

schema = {"type": "object", "properties": {"x": {"type": "integer", "minimum": 1}}}
with patch.object(Draft202012Validator, "check_schema",
                  wraps=Draft202012Validator.check_schema) as check:
    check_tool_schema(schema)
    check_tool_schema(schema.copy())
    assert check.call_count == 1
    schema["properties"]["x"]["minimum"] = 2
    check_tool_schema(schema)
    assert check.call_count == 2
    for _ in range(2):
        try:
            check_tool_schema({"type": "nonexistent"})
        except SchemaError:
            pass
        else:
            raise AssertionError("Invalid tool schema accepted")
    assert check.call_count == 4
    large = {"type": "object", "description": "a" * 16500}
    check_tool_schema(large)
    check_tool_schema(large)
    assert check.call_count == 6

try:
    parse_call("<function=add>\n<parameter=x>\n1\n</parameter>\n</function>",
               {"add": {"parameters": schema}})
except ValueError:
    pass
else:
    raise AssertionError("Old minimum still accepted")
print("Changed, invalid, oversized and repeated tool schemas passed")
