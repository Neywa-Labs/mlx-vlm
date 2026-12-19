import importlib.util
import json
from pathlib import Path

import pytest

_PARSER_PATH = Path(__file__).resolve().parents[1] / "tools" / "parsers" / "mistral.py"
_spec = importlib.util.spec_from_file_location(
    "mistral_parser_under_test", _PARSER_PATH
)
mistral = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mistral)


@pytest.mark.parametrize(
    "name,arguments",
    [
        ("application-info", {}),
        ("database-schema", {"filter": "product_variants", "summary": True}),
        ("get-absolute-url", {"path": "/catalogo/AB-073"}),
        ("mcp__laravel-boost__database-schema", {"filter": "products"}),
        ("get_weather", {"city": "Paris"}),
    ],
)
def test_tekken_tool_call_preserves_name_and_arguments(name, arguments):
    payload = f"{name}[ARGS]{json.dumps(arguments)}"

    assert mistral.parse_tool_call(payload) == {"name": name, "arguments": arguments}


def test_json_tool_call_keeps_hyphenated_name():
    call = {"name": "database-schema", "arguments": {"filter": "products"}}

    assert mistral.parse_tool_call(json.dumps([call])) == [call]
