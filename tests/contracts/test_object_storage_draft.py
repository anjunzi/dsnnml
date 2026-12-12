"""Draft exchange contract only; never enables remote production input."""

import copy
import json
from pathlib import Path

import pytest

from dsnnml.domain.artifacts import ArtifactRef

ROOT = Path(__file__).resolve().parents[2]


def test_object_reference_draft_is_explicit_and_not_a_runtime_artifact():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "contracts/object-storage-reference.draft.schema.json").read_text(encoding="utf-8"))
    example = json.loads((ROOT / "contracts/examples/object-storage-reference.draft.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(example)
    with pytest.raises(ValueError, match="unknown artifact reference fields"):
        ArtifactRef.from_value(example)
    for key in ("version_id", "storage_profile", "bucket", "key"):
        missing = copy.deepcopy(example)
        del missing["storage"][key]
        assert not validator.is_valid(missing)
    for changed in ("", "null"):
        bad = copy.deepcopy(example)
        bad["storage"]["version_id"] = changed
        assert not validator.is_valid(bad)
    for field, value in (("endpoint", "https://untrusted.invalid"), ("secret_key", "not-a-secret")):
        bad = copy.deepcopy(example)
        bad["storage"][field] = value
        assert not validator.is_valid(bad)
    for key, value in (("checksum", "etag:example"), ("size_bytes", 0), ("size_bytes", True)):
        bad = copy.deepcopy(example)
        bad[key] = value
        assert not validator.is_valid(bad)

