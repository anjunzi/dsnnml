"""One-epoch real LSTM, existing manager, simulated S3; no real remote writes."""

import hashlib
import time
from pathlib import Path
from threading import Event

import onnx  # noqa: F401 -- preserve Windows native import order before torch

from dsnnml.service.job_manager import JobManager
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from tests.service.s3_memory_support import MemoryS3 as MemoryS3
from tests.service.test_lstm_snapshot_api import _request


def output_service():
    from dsnnml.service.s3_publication_service import S3PublicationService

    path = Path(__file__).resolve().parents[2] / "contracts/examples/s3-publication-service.json"
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    sdk = MemoryS3()
    return S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk)), sdk


def wait(manager, job_id):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        result = manager.get(job_id)
        if result["status"] in {"failed", "succeeded", "canceled"}:
            return result
        Event().wait(.02)
    raise AssertionError("bounded synthetic publication did not finish")


def test_real_lstm_cpu_failed_publication_retries_without_training_or_reexport(tmp_path):
    outputs, sdk = output_service()
    body = _request(tmp_path)
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    order = dict(body, order_id="cpu-publication", initialization_policy="fresh")
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    manager = JobManager(tmp_path / "jobs", runner=runner, s3_outputs=outputs)
    try:
        pending, _, _ = manager.submit_production_order(order=order, device="cpu", delivery_options=body["delivery_options"])
        failed = wait(manager, pending["job_id"])
        assert failed["status"] == "failed", failed
        assert failed["s3_publication_required"]["contract"] == "s3-service-prepared-publication-v1"
        assert failed["s3_publication_preparation"]["state"] == "returned"
        assert failed["s3_publication_preparation"]["outcome"] == "normal"
        assert failed["s3_publication_handoff"]["phase"] == "started"
        assert failed["s3_publication_handoff"]["execution_binding"] == failed["s3_publication_execution"]["binding"]
        assert "s3_publication_settlement" in failed, failed.get("error")
        assert failed["s3_publication_settlement"]["stop_confirmed"] is True
        root = manager._job_dir(pending["job_id"])
        files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in root.rglob("*") if p.is_file() and p.name != "status.json"}
        # Original data unavailable: publication retry must not rematerialize it.
        (tmp_path / "windows.parquet").rename(tmp_path / "unavailable.parquet")
        retried, _ = manager.retry(pending["job_id"], idempotency_key="publish-only")
        result = wait(manager, retried["job_id"])
        assert result["status"] == "succeeded", result
        assert result["summary"] == failed["summary"]
        assert len(sdk.objects) == 3
        assert sum(key.endswith("model.onnx") for key in sdk.puts) == 1
        assert {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files} == files
        assert not (manager._job_dir(retried["job_id"]) / "onnx").exists()
    finally:
        manager.shutdown()
        outputs.store.close()
