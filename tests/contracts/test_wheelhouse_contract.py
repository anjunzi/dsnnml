from __future__ import annotations

import json
from pathlib import Path

import pytest

from dsnnml.service import wheelhouse
from tests.contracts.test_file_contracts import _validate
from tests.service.test_wheel_archive import write_wheel


def test_wheelhouse_schema_is_strict_and_fixed_to_current_delivery_set():
    root = Path(__file__).resolve().parents[2]
    schema = json.loads(
        (root / "contracts" / "python-wheelhouse-manifest.schema.json").read_text(
            encoding="utf-8"
        )
    )

    assert schema["$schema"].endswith("2020-12/schema")
    assert schema["additionalProperties"] is False
    assert schema["properties"]["file_count"]["const"] == 47
    assert schema["properties"]["files"]["minItems"] == 47
    assert schema["properties"]["files"]["maxItems"] == 47
    assert schema["properties"]["target"]["properties"]["python_abi"]["const"] == "cp38"
    assert schema["properties"]["inputs"]["properties"]["pytorch"]["const"].endswith(
        "+cpu"
    )


def test_generated_wheelhouse_manifest_matches_public_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = Path(__file__).resolve().parents[2]
    lock_file = root / "deployment" / "docker" / "requirements-service-py38.lock"
    expected = wheelhouse.expected_distributions(lock_file)
    for name, version in expected.items():
        write_wheel(tmp_path / f"{name.replace('-', '_')}-{version}-py3-none-any.whl",
                    name, version)
    monkeypatch.setattr(wheelhouse.platform, "python_version", lambda: "3.8.20")
    manifest = wheelhouse.build_wheelhouse_manifest(
        output_dir=tmp_path,
        lock_file=lock_file,
        expected=expected,
        generated_at="2026-08-12T00:00:00+00:00",
    )
    schema = json.loads(
        (root / "contracts" / "python-wheelhouse-manifest.schema.json").read_text(
            encoding="utf-8"
        )
    )

    _validate(schema, manifest)
    assert set(manifest["inputs"]["runtime_lock"]) == {"logical_path", "sha256"}
