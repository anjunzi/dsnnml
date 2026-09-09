from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.verify_deployed_service import ServiceClient, load_request

ROOT = Path(__file__).resolve().parents[2]


def test_sample_orders_are_remapped_without_changing_source_files():
    request_path = (
        ROOT
        / "sample_data"
        / "minimal_field_chain"
        / "production_order.local.json"
    )
    original = request_path.read_bytes()

    payload = load_request(request_path, Path("/opt/dsnnml/sample_data"))

    uris = {binding["uri"] for binding in payload["data_bindings"].values()}
    assert uris == {
        "/opt/dsnnml/sample_data/minimal_field_chain/field_training_minimal.npz"
    }
    assert payload["idempotency_key"].startswith("deployment-smoke-minimal_field_chain-")
    assert request_path.read_bytes() == original


def test_all_checked_in_sample_artifact_hashes_match():
    request_paths = sorted(
        (ROOT / "sample_data").glob("minimal_*/production_order*.local.json")
    )
    assert len(request_paths) == 11
    for request_path in request_paths:
        payload = load_request(request_path, Path("/opt/dsnnml/sample_data"))
        assert payload["data_bindings"]


@pytest.mark.parametrize(
    "url",
    [
        "https://api:8080",
        "http://user:secret@api:8080",
        "http://api:8080?token=secret",
        "http://api:8080/api",
        "file:///tmp/socket",
    ],
)
def test_service_client_rejects_non_internal_plain_http_origins(url: str):
    with pytest.raises(ValueError):
        ServiceClient(url)


def test_sample_requests_remain_valid_json():
    for request_path in (ROOT / "sample_data").glob(
        "minimal_*/production_order*.local.json"
    ):
        assert isinstance(json.loads(request_path.read_text(encoding="utf-8")), dict)
