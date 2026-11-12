"""Request descriptions explain actual gated recovery, not a blanket refusal."""

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


def test_public_control_descriptions_match_recovery_without_enabling_it(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        submission = schemas["ProductionOrderSubmit"]["properties"]["training_control"]["description"]
        retraining = schemas["RetrainRequest"]["properties"]["initialization_policy"]["description"]
        for description in (submission, retraining):
            assert "完整epoch" in description and "仅交付" in description
            assert "资格" in description and "同根剩余预算" in description
            assert "尚未开放" not in description
        assert "Windows" in submission and "fresh" in retraining
        capability = client.get("/capabilities/cnn-training-control").json()
        assert not capability["submission_supported"]
        assert not capability["retry_supported"] and not capability["retraining_supported"]
        assert client.get("/jobs").json()["jobs"] == []
