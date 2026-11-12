"""Installation checks exercise public contracts without dispatching training."""

from pathlib import Path

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


def test_current_contract_checker_observes_shapes_preflight_and_closed_gates(tmp_path):
    from scripts.verify_installed_catalog import verify_current_contracts

    def forbidden(*args, **kwargs):
        raise AssertionError("read-only installation acceptance dispatched training")

    source = Path(__file__).resolve().parents[2]
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        result = verify_current_contracts(client, source)
        assert result == {"shape_examples_checked": 36, "production_preflight_examples_checked": 16,
                          "production_preflight_verified": True, "multi_tpe_capabilities_verified": True,
                          "saved_lstm_combination_schema_verified": True,
                          "download_and_sse_contracts_verified": True,
                          "control_recovery_descriptions_verified": True}
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
