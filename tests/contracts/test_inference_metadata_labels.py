"""Published inference descriptions use bounded, nonblank, control-free labels."""
import json
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS = ("field", "graph-field", "temporal-field", "cnn-temporal")


def label_validator(name):
    schema = json.loads((ROOT / "contracts" / (name + "-inference-metadata-v1.schema.json")).read_bytes())
    jsonschema.Draft202012Validator.check_schema(schema)
    # Exercise the reusable label definition published to external validators.
    return jsonschema.Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/label"})


@pytest.mark.parametrize("name", SCHEMAS)
def test_public_metadata_labels_accept_names_and_units(name):
    validator = label_validator(name)
    for value in ("F", "temperature", "温度", "Pa", "m/s", "入口 温度", " label ", "x" * 128):
        validator.validate(value)


@pytest.mark.parametrize("name", SCHEMAS)
def test_public_metadata_labels_reject_blank_oversize_and_control_characters(name):
    validator = label_validator(name)
    invalid = ["", " ", "\u3000", "\u00a0", " \u3000 ", "x" * 129, None, 1, True]
    for code in range(32):
        invalid.extend((chr(code), "label" + chr(code), chr(code) + "label", "a" + chr(code) + "b"))
    for value in invalid:
        assert not validator.is_valid(value), (name, repr(value))
