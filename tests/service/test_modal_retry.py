"""Real minimal fit with an injected export fault; HTTP retry uses real state."""

import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from tests.domain.test_modal_production import graph
from tests.service.test_cnn_api import _wait
from tests.service.test_modal_dataset import artifact


def test_modal_failed_export_retry_preserves_source(tmp_path, monkeypatch):
    import dsnnml.service.modal_execution as module

    original = module.export_modal_onnx

    def fail_export(*args, **kwargs):
        raise OSError("injected modal export failure")

    monkeypatch.setattr(module, "export_modal_onnx", fail_export)
    recipe = graph()
    recipe["nodes"][0]["parameters"].update(hidden=4, epochs=2, batch_size=2)
    request = {"order_id": "modal-retry", "name": "modal retry", "device": "cpu",
               "requested_delivery_format": "onnx", "recipe_snapshot": recipe,
               "data_bindings": {"modal.training_data": artifact(tmp_path)}, "acceptance_criteria": []}
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("ModalTruncationCompensator"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        failed = _wait(client, source)
        assert failed["status"] == "failed", failed
        source_root = tmp_path / "jobs" / source / "modal/in_progress"
        before = {p.name: p.read_bytes() for p in source_root.iterdir() if p.is_file()}
        assert any(name.endswith("-resume.json") for name in before)
        preview = client.get(f"/jobs/{source}/checkpoint-validation")
        assert preview.status_code == 200, preview.text
        assert preview.json()["status"] == "files_verified", preview.text
        retention = client.post(f"/jobs/{source}/modal-cleanup/preview")
        assert retention.status_code == 200, retention.text
        retained = retention.json()
        assert retained["checks"]["artifacts_status"] == "files_verified"
        assert retained["cleanup_allowed"] is retained["execution_supported"] is False
        assert "MODAL_RETENTION_NOT_RELEASED" in {item["code"] for item in retained["blockers"]}
        assert {p.name: p.read_bytes() for p in source_root.iterdir() if p.is_file()} == before
        monkeypatch.setattr(module, "export_modal_onnx", original)

        updates = []

        def no_update(*args, **kwargs):
            updates.append(True)
            raise AssertionError("completed epoch retry attempted an optimizer update")

        monkeypatch.setattr(torch.optim.AdamW, "step", no_update)
        response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "modal-recovery"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = _wait(client, target)
        assert result["status"] == "succeeded", result
        card = client.get(f"/jobs/{target}/card").json()
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert card["training"]["resumed_from_epoch"] == 2
        assert {p.name: p.read_bytes() for p in source_root.iterdir() if p.is_file()} == before
        checkpoint = next(source_root.glob("*.pt"))
        checkpoint.write_bytes(b"corrupt-checkpoint-test-fixture")
        for fault in ("corrupt", "missing"):
            if fault == "missing":
                checkpoint.unlink()
            damaged = {p.name: p.read_bytes() for p in source_root.iterdir() if p.is_file()}
            preview = client.get(f"/jobs/{source}/checkpoint-validation")
            assert preview.status_code == 200, preview.text
            assert preview.json()["nodes"][0]["status"] == "rejected", preview.text
            rejected = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "modal-" + fault})
            assert rejected.status_code == 202, rejected.text
            rejected_id = rejected.json()["job_id"]
            failed_retry = _wait(client, rejected_id)
            assert failed_retry["status"] == "failed", failed_retry
            assert client.get(f"/jobs/{rejected_id}/model").status_code != 200
            assert {p.name: p.read_bytes() for p in source_root.iterdir() if p.is_file()} == damaged
        assert updates == []
    assert not list((tmp_path / "jobs" / target / "modal/in_progress").glob("*-resume.json"))
