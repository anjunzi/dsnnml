"""Intermediate actual delivery-only service crash; explicit live CLI only."""
import json
import multiprocessing
import socket
import time
from contextlib import contextmanager

import httpx

from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.stage_manifest import StageManifestStore
from scripts.verify_minio_publication import inventory
from tests.service.minio_publication_acceptance import preserved


@contextmanager
def delivery_tip(*, output, config, common, credentials, owner, root, files, partial, root_count, enabled):
    if not enabled:
        yield None
        return
    from tests.service.minio_service_exit_acceptance import _serve

    jobs = output / "jobs"
    repository = ReadOnlyRunRepository(jobs / "control_plane.sqlite3")
    context = multiprocessing.get_context("spawn")
    reached = context.Event()
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    process = context.Process(target=_serve, args=(output, config, common, credentials, port, reached, "manifest"))
    process.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=5) as api:
            deadline = time.monotonic() + 30
            while True:
                assert process.is_alive(), "owned middle service exited before readiness"
                try:
                    if api.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                assert time.monotonic() < deadline, "owned middle startup exceeded original 30s bound"
                time.sleep(.1)
            failed_root = api.get(f"/jobs/{root}").json()
            assert failed_root["status"] == "failed", failed_root
            stopped_root = repository.get_run_with_order(root)
            assert stopped_root["run"]["s3_publication_settlement"]["stop_confirmed"] is True
            assert stopped_root["run"]["s3_publication_execution"]["outcome"] == "process_exit"
            response = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "interrupted-second-generation"})
            assert response.status_code == 202, response.text
            middle = response.json()["job_id"]
            assert reached.wait(20), api.get(f"/jobs/{middle}").text
            live = repository.get_run_with_order(middle)["run"]
            assert live["status"] == "running" and live["attempt"] == 2
            execution = live["s3_publication_execution"]
            assert execution["state"] == "active" and execution["owner"]["identity"]["pid"] == process.pid
            assert live["s3_publication"]["intent_json"] == stopped_root["run"]["s3_publication"]["intent_json"]
            assert [a["run_id"] for a in live["s3_publication_retry"]["ancestors"]] == [root]
            assert set(live["s3_publication"]["receipts"]) == {"model", "model_card", "inference_metadata"}
            denied = api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "middle-still-alive"})
            assert denied.status_code == 409 and len(api.get("/jobs").json()["jobs"]) == root_count + 1, denied.text
            assert repository.get_run_with_order(root) == stopped_root and preserved(jobs / root) == files
            assert not StageManifestStore(jobs / middle / "stages").list()
            assert not (jobs / middle / "onnx").exists() and not (jobs / middle / "inference_metadata.json").exists()
            assert not [e for e in api.get(f"/jobs/{middle}/events").json() if e["event"] == "epoch"]
            versions = [r for r in inventory(owner) if r[0].startswith(config.profile.write_prefixes[0])]
            committed = json.loads((output / "committed-manifest.json").read_bytes())
            assert len(versions) == 4 and all(row in versions for row in partial)
            assert any(r[0] == committed["key"] and r[1] == committed["version_id"] for r in versions)
            pid = process.pid
            process.kill()
            process.join(timeout=10)
            assert process.exitcode == -9, "owned middle service SIGKILL not observed"
            result = dict(job_id=middle, pid=pid, exit_code=process.exitcode, active_binding=execution["binding"],
                          live_run=live, stopped_root=stopped_root, failed_root=failed_root,
                          versions=versions, committed_manifest=committed, training_executed=False)
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        process.close()
    yield result
