from __future__ import annotations

import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.node_runner import (
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeRuntimeResources,
)
from dsnnml.service.remote_execution_http import (
    REMOTE_HTTP_MAX_MESSAGE_BYTES,
    VERIFIED_MTLS_PEER_SCOPE_KEY,
    RemoteWorkerGrant,
    StaticRemoteWorkerAuthorizer,
    VerifiedMTLSPeer,
    create_internal_remote_app,
)
from dsnnml.service.remote_execution_protocol import (
    RemoteNodeCancelRequest,
    RemoteNodeState,
    RemoteNodeStatus,
    RemoteNodeTask,
    RemoteResourceRequirements,
)
from dsnnml.service.remote_execution_repository import RemoteExecutionRepository
from dsnnml.service.remote_metrics import RemoteControlMetrics

IDENTITY = "spiffe://dsnnml.local/worker/pool-a"
FINGERPRINT = "a" * 64
WORKER_ID = "worker-a-01"


class _InjectVerifiedPeer:
    def __init__(self, app, peer: VerifiedMTLSPeer) -> None:
        self.app = app
        self.peer = peer

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            scope = dict(scope)
            scope[VERIFIED_MTLS_PEER_SCOPE_KEY] = self.peer
        await self.app(scope, receive, send)


def _task() -> RemoteNodeTask:
    artifact = ArtifactRef(
        artifact_id="input",
        uri="s3://dsnnml-tests/run-http/input.npz",
        kind="dataset",
        format="application/x-npz",
        checksum="sha256:" + "b" * 64,
        version="1.0",
    )
    request = NodeExecutionRequest(
        request_id="run-http:stage-1:pod",
        envelope=NodeExecutionEnvelope(
            graph_id="graph-http",
            component="PODReducer",
            node_id="pod",
            stage_id="stage-1",
            input_ports=("snapshots",),
            output_ports=("coefficients",),
            inputs={"snapshots": artifact},
            parameters={"rank": 2},
            execution_fingerprint="f" * 64,
        ),
        runtime=NodeRuntimeResources(
            run_id="run-http",
            workspace_uri="s3://dsnnml-tests/run-http/workspace.json",
            device="cpu",
            metadata={"executor": "remote"},
        ),
    )
    return RemoteNodeTask(
        execution_id=request.request_id,
        idempotency_key="run-http:stage-1:pod:attempt-1",
        attempt=1,
        request=request,
        output_base_uri="s3://dsnnml-tests/run-http/stage-1/pod/",
        created_at=datetime.now(timezone.utc).isoformat(),
        timeout_seconds=600,
        lease_seconds=30,
        requirements=RemoteResourceRequirements(
            cpu_cores=2,
            memory_mb=2048,
            capabilities=("PODReducer", "python38"),
        ),
    )


def _authorizer() -> StaticRemoteWorkerAuthorizer:
    return StaticRemoteWorkerAuthorizer(
        {
            IDENTITY: RemoteWorkerGrant(
                worker_id_prefixes=("worker-a-",),
                capabilities=frozenset({"PODReducer", "python38"}),
                max_cpu_cores=8,
                max_memory_mb=16384,
                max_slots=2,
            )
        }
    )


def _app(repository: RemoteExecutionRepository):
    return create_internal_remote_app(
        repository,
        authorizer=_authorizer(),
        claim_poll_interval_seconds=0.01,
    )


def _trusted_client(repository: RemoteExecutionRepository) -> TestClient:
    peer = VerifiedMTLSPeer(IDENTITY, FINGERPRINT)
    return TestClient(_InjectVerifiedPeer(_app(repository), peer))


def _registration() -> dict:
    return {
        "runtime_version": "Python 3.8.10 / dsnnml 0.1.0",
        "capabilities": ["PODReducer", "python38"],
        "cpu_cores": 4,
        "memory_mb": 4096,
        "accelerator_kind": "",
        "accelerator_count": 0,
        "max_slots": 1,
        "available_slots": 1,
    }


def _register(client: TestClient) -> None:
    response = client.put(
        f"/internal/remote/v1/workers/{WORKER_ID}",
        json=_registration(),
    )
    assert response.status_code == 200, response.text


def _claim_body() -> dict:
    return {
        "worker_id": WORKER_ID,
        "capabilities": ["PODReducer", "python38"],
        "available_slots": 1,
        "wait_seconds": 1,
        "claim_seconds": 10,
    }


def _running_status(task: RemoteNodeTask, *, progress: float = 0.1) -> RemoteNodeStatus:
    now = datetime.now(timezone.utc)
    return RemoteNodeStatus(
        execution_id=task.execution_id,
        idempotency_key=task.idempotency_key,
        attempt=task.attempt,
        sequence=2,
        state=RemoteNodeState.RUNNING,
        occurred_at=now.isoformat(),
        worker_id=WORKER_ID,
        progress=progress,
        lease_expires_at=(now + timedelta(seconds=20)).isoformat(),
    )


def test_headers_cannot_forge_mtls_identity_and_internal_openapi_is_disabled(tmp_path):
    repository = RemoteExecutionRepository(tmp_path / "remote")
    with TestClient(_app(repository)) as client:
        response = client.put(
            f"/internal/remote/v1/workers/{WORKER_ID}",
            json=_registration(),
            headers={
                "X-SSL-Client-S-DN": IDENTITY,
                "X-Verified-Client-Cert": FINGERPRINT,
            },
        )
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "REMOTE_MTLS_REQUIRED"
        assert response.headers["x-request-id"]
        assert client.get("/openapi.json").status_code == 404
        assert client.get("/docs").status_code == 404

    with TestClient(create_app(jobs_dir=tmp_path / "public")) as public_client:
        paths = public_client.get("/openapi.json").json()["paths"]
        assert not any(path.startswith("/internal/remote/") for path in paths)


def test_registration_enforces_identity_pool_capabilities_and_message_limit(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    with _trusted_client(repository) as client:
        response = client.put(
            f"/internal/remote/v1/workers/{WORKER_ID}",
            json=_registration(),
            headers={"X-Request-ID": "register-001"},
        )
        assert response.status_code == 200
        assert response.headers["x-request-id"] == "register-001"
        assert response.json()["worker"]["service_identity"] == IDENTITY

        unauthorized = dict(_registration())
        unauthorized["capabilities"] = ["PODReducer", "python38", "SACAgent"]
        response = client.put(
            f"/internal/remote/v1/workers/{WORKER_ID}",
            json=unauthorized,
        )
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "REMOTE_WORKER_FORBIDDEN"

        response = client.put(
            f"/internal/remote/v1/workers/{WORKER_ID}",
            content=b'{' + b'"padding":"' + b"x" * REMOTE_HTTP_MAX_MESSAGE_BYTES,
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "REMOTE_MESSAGE_TOO_LARGE"


def test_claim_replay_returns_same_attempt_without_consuming_another_slot(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task())
    with _trusted_client(repository) as client:
        _register(client)
        first = client.post("/internal/remote/v1/claims:poll", json=_claim_body())
        second = client.post("/internal/remote/v1/claims:poll", json=_claim_body())

    assert first.status_code == second.status_code == 200
    assert first.json()["task"] == second.json()["task"]
    assert first.json()["claim_expires_at"] == second.json()["claim_expires_at"]
    worker = repository.get_worker(WORKER_ID)
    assert worker is not None
    assert worker.available_slots == 0


def test_status_replay_conflict_attempt_reconciliation_and_cancel_ack(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    task = _task()
    repository.enqueue_task(task)
    with _trusted_client(repository) as client:
        _register(client)
        assert client.post(
            "/internal/remote/v1/claims:poll", json=_claim_body()
        ).status_code == 200
        cancel = RemoteNodeCancelRequest(
            cancel_id="cancel-http-01",
            execution_id=task.execution_id,
            idempotency_key=task.idempotency_key,
            attempt=task.attempt,
            reason="operator requested cancellation",
            requested_at=datetime.now(timezone.utc).isoformat(),
        )
        repository.request_cancel(cancel)

        status = _running_status(task)
        path = (
            f"/internal/remote/v1/attempts/{task.execution_id}/{task.attempt}/status"
            f"?worker_id={WORKER_ID}"
        )
        first = client.put(path, json=status.to_dict())
        replay = client.put(path, json=status.to_dict())
        conflict = client.put(path, json=replace(status, progress=0.2).to_dict())
        snapshot = client.get(
            f"/internal/remote/v1/attempts/{task.execution_id}/{task.attempt}",
            params={"worker_id": WORKER_ID},
        )
        acknowledged = client.put(
            "/internal/remote/v1/cancellations/cancel-http-01:ack",
            json={"worker_id": WORKER_ID},
        )

    assert first.status_code == replay.status_code == 200
    assert first.json()["accepted_sequence"] == 2
    assert first.json()["pending_cancel"]["cancel_id"] == "cancel-http-01"
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "REMOTE_LEDGER_CONFLICT"
    assert snapshot.status_code == 200
    assert snapshot.json()["attempt"]["latest_status"]["state"] == "running"
    assert acknowledged.status_code == 200
    assert acknowledged.json()["cancel"]["cancel_id"] == "cancel-http-01"


def test_long_poll_returns_204_after_bounded_wait(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    with _trusted_client(repository) as client:
        _register(client)
        started = time.monotonic()
        response = client.post("/internal/remote/v1/claims:poll", json=_claim_body())
        elapsed = time.monotonic() - started

    assert response.status_code == 204
    assert 0.8 <= elapsed < 2.5
    assert response.headers["x-request-id"]


def test_same_pool_worker_cannot_read_report_or_ack_another_workers_attempt(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    task = _task()
    repository.enqueue_task(task)
    other_worker = "worker-a-02"
    with _trusted_client(repository) as client:
        _register(client)
        assert client.put(f"/internal/remote/v1/workers/{other_worker}", json=_registration()).status_code == 200
        assert client.post("/internal/remote/v1/claims:poll", json=_claim_body()).status_code == 200
        cancel = RemoteNodeCancelRequest(cancel_id="owner-cancel", execution_id=task.execution_id,
            idempotency_key=task.idempotency_key, attempt=task.attempt, reason="owner cancellation",
            requested_at=datetime.now(timezone.utc).isoformat())
        repository.request_cancel(cancel)
        before = repository.get_attempt(task.execution_id, task.attempt)
        path = f"/internal/remote/v1/attempts/{task.execution_id}/{task.attempt}"
        response = client.get(path, params={"worker_id": other_worker})
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "REMOTE_ATTEMPT_FORBIDDEN"
        status = replace(_running_status(task), worker_id=other_worker)
        response = client.put(path + "/status", params={"worker_id": other_worker}, json=status.to_dict())
        assert response.status_code == 403, response.text
        assert response.json()["error"]["code"] == "REMOTE_WORKER_FORBIDDEN"
        response = client.put("/internal/remote/v1/cancellations/owner-cancel:ack", json={"worker_id": other_worker})
        assert response.status_code == 403, response.text
        assert response.json()["error"]["code"] == "REMOTE_WORKER_FORBIDDEN"
        assert repository.get_attempt(task.execution_id, task.attempt) == before
        owner_status = _running_status(task).to_dict()
        assert client.put(path + "/status", params={"worker_id": WORKER_ID},
                          json=owner_status).status_code == 200
        before_replay = repository.get_attempt(task.execution_id, task.attempt)
        response = client.put(path + "/status", params={"worker_id": other_worker},
                              json=owner_status)
        assert response.status_code == 403, response.text
        assert response.json()["error"]["code"] == "REMOTE_WORKER_FORBIDDEN"
        assert repository.get_attempt(task.execution_id, task.attempt) == before_replay
        assert client.put(path + "/status", params={"worker_id": WORKER_ID},
                          json=owner_status).status_code == 200
        assert client.put("/internal/remote/v1/cancellations/owner-cancel:ack",
                          json={"worker_id": WORKER_ID}).status_code == 200


def test_metrics_require_an_explicit_observer_identity_and_have_bounded_labels(tmp_path):
    metrics = RemoteControlMetrics(
        server_certificate_not_after="2026-09-01T00:00:00Z",
    )
    repository = RemoteExecutionRepository(
        tmp_path,
        replay_observer=metrics.record_replay,
    )
    replayed_task = _task()
    repository.enqueue_task(replayed_task)
    repository.enqueue_task(replayed_task)
    app = create_internal_remote_app(
        repository,
        authorizer=_authorizer(),
        metrics=metrics,
        observer_identities=frozenset({IDENTITY}),
    )
    peer = VerifiedMTLSPeer(IDENTITY, FINGERPRINT)
    with TestClient(_InjectVerifiedPeer(app, peer)) as client:
        _register(client)
        response = client.get("/internal/remote/v1/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert 'dsnnml_remote_workers{state="registered"} 1' in response.text
    assert 'dsnnml_remote_http_requests_total{operation="register",status="200"} 1' in response.text
    assert 'dsnnml_remote_ledger_operation_seconds_count{operation="register"} 1' in response.text
    assert 'dsnnml_remote_replays_total{operation="enqueue"} 1' in response.text
    assert 'dsnnml_remote_certificate_expiry_seconds{kind="server"}' in response.text

    forbidden_peer = VerifiedMTLSPeer("spiffe://dsnnml.local/worker/other", "b" * 64)
    with TestClient(_InjectVerifiedPeer(app, forbidden_peer)) as client:
        forbidden = client.get("/internal/remote/v1/metrics")
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["code"] == "REMOTE_OBSERVER_FORBIDDEN"
