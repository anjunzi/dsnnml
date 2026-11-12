"""Read-only preview routing; state fixtures are not trained Run evidence."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


@pytest.mark.parametrize("state", ["queued", "running", "failed", "canceled", "succeeded"])
def test_preview_never_authorizes_deletion(tmp_path, monkeypatch, state):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        manager = app.state.manager
        monkeypatch.setattr(manager, "get", lambda _: {"job_id": "fixture", "order_id": "order", "status": state})
        monkeypatch.setattr(manager._orders, "get", lambda _: {"order": {"recipe_snapshot": {
            "nodes": [{"component": "ModalTruncationCompensator"}]}}})
        # Missing progress is intentionally not evidence of reclaimable space.
        response = client.post("/jobs/fixture/modal-cleanup/preview")
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["status"] == "blocked"
        assert report["cleanup_allowed"] is report["execution_supported"] is False
        assert report["observations_atomic"] is False
        assert report["estimated_reclaimable_bytes"] is None
        assert "MODAL_RETENTION_NOT_RELEASED" in {item["code"] for item in report["blockers"]}
        assert not (tmp_path / "fixture").exists()


def test_missing_and_other_graph_are_not_modal_previews(tmp_path, monkeypatch):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        assert client.post("/jobs/missing/modal-cleanup/preview").status_code == 404
        manager = app.state.manager
        monkeypatch.setattr(manager, "get", lambda _: {"job_id": "fixture", "order_id": "order", "status": "failed"})
        monkeypatch.setattr(manager._orders, "get", lambda _: {"order": {"recipe_snapshot": {
            "nodes": [{"component": "LSTMBlackbox"}]}}})
        assert client.post("/jobs/fixture/modal-cleanup/preview").status_code == 409
        schema = client.get("/openapi.json").json()
        assert "/jobs/{job_id}/modal-cleanup/preview" in schema["paths"]
