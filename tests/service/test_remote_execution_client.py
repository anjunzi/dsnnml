from __future__ import annotations

import json

import httpx
import pytest

from dsnnml.service.remote_execution_client import (
    RemoteExecutionHTTPClient,
    RemoteTransportError,
)

WORKER_ID = "worker-a-01"
IDENTITY = "spiffe://dsnnml.local/worker/pool-a"


@pytest.mark.parametrize("field", ["connect_timeout_seconds", "read_margin_seconds"])
@pytest.mark.parametrize("value", [True, 0, -1, "5", float("nan"), float("inf"), -float("inf")])
def test_client_rejects_invalid_timeout_before_transport(field, value):
    transport = httpx.MockTransport(lambda request: pytest.fail("invalid timing must not send a request"))
    with pytest.raises(ValueError, match=field + " must be finite and positive"):
        RemoteExecutionHTTPClient.for_test("https://remote.internal.test", worker_id=WORKER_ID,
                                           transport=transport, **{field: value})


def _client(handler) -> RemoteExecutionHTTPClient:
    return RemoteExecutionHTTPClient.for_test(
        "https://remote.internal.test",
        worker_id=WORKER_ID,
        transport=httpx.MockTransport(handler),
    )


def _registration_response(request_id: str) -> dict:
    return {
        "request_id": request_id,
        "worker": {
            "worker_id": WORKER_ID,
            "service_identity": IDENTITY,
            "capabilities": ["PODReducer", "python38"],
            "cpu_cores": 4,
            "memory_mb": 4096,
            "accelerator_kind": "",
            "accelerator_count": 0,
            "max_slots": 1,
            "available_slots": 1,
            "last_seen_at": "2026-08-05T06:00:00Z",
        },
        "heartbeat_seconds": 20,
        "claim_wait_seconds": {"minimum": 1, "maximum": 30},
        "server_time": "2026-08-05T06:00:00Z",
    }


def test_production_client_requires_https_and_certificate_files(tmp_path):
    with pytest.raises(ValueError, match="must use https"):
        RemoteExecutionHTTPClient(
            "http://remote.internal.test",
            worker_id=WORKER_ID,
            ca_bundle=tmp_path / "ca.pem",
            certificate=tmp_path / "worker.pem",
            private_key=tmp_path / "worker.key",
        )

    with pytest.raises(FileNotFoundError, match="ca_bundle"):
        RemoteExecutionHTTPClient(
            "https://remote.internal.test",
            worker_id=WORKER_ID,
            ca_bundle=tmp_path / "ca.pem",
            certificate=tmp_path / "worker.pem",
            private_key=tmp_path / "worker.key",
        )


def test_client_registration_serializes_declaration_and_preserves_request_id():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "PUT"
        assert request.url.path == f"/internal/remote/v1/workers/{WORKER_ID}"
        assert request.headers["x-request-id"] == "worker-register-01"
        payload = json.loads(request.content)
        assert payload["runtime_version"] == "Python 3.8.10"
        assert payload["capabilities"] == ["PODReducer", "python38"]
        return httpx.Response(
            200,
            json=_registration_response("worker-register-01"),
            headers={"X-Request-ID": "worker-register-01"},
        )

    with _client(handler) as client:
        acknowledgement = client.register_worker(
            runtime_version="Python 3.8.10",
            capabilities=("PODReducer", "python38"),
            cpu_cores=4,
            memory_mb=4096,
            request_id="worker-register-01",
        )

    assert acknowledgement.worker.worker_id == WORKER_ID
    assert acknowledgement.heartbeat_seconds == 20
    assert acknowledgement.maximum_claim_wait_seconds == 30
    assert acknowledgement.request_id == "worker-register-01"


def test_client_poll_uses_read_margin_and_maps_204_to_no_claim():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/internal/remote/v1/claims:poll"
        payload = json.loads(request.content)
        assert payload["wait_seconds"] == 1
        assert request.extensions["timeout"] == dict(connect=5.0, read=6.0, write=5.0, pool=5.0)
        return httpx.Response(204, headers={"X-Request-ID": "poll-01"})

    with _client(handler) as client:
        claim = client.poll_claim(
            capabilities=("PODReducer", "python38"),
            available_slots=1,
            wait_seconds=1,
            request_id="poll-01",
        )

    assert claim is None


def test_client_maps_structured_server_conflict():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={
                "request_id": "status-01",
                "error": {
                    "code": "REMOTE_LEDGER_CONFLICT",
                    "message": "status sequence was reused",
                    "retryable": False,
                },
            },
            headers={"X-Request-ID": "status-01"},
        )

    with _client(handler) as client:
        with pytest.raises(RemoteTransportError) as raised:
            client.acknowledge_cancel("cancel-01", request_id="status-01")

    assert raised.value.code == "REMOTE_LEDGER_CONFLICT"
    assert raised.value.status_code == 409
    assert raised.value.request_id == "status-01"
    assert raised.value.retryable is False


def test_client_maps_timeout_without_automatic_retry():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("simulated timeout", request=request)

    with _client(handler) as client:
        with pytest.raises(RemoteTransportError) as raised:
            client.poll_claim(
                capabilities=("PODReducer", "python38"),
                available_slots=1,
                wait_seconds=1,
                request_id="poll-timeout-01",
            )

    assert calls == 1
    assert raised.value.code == "REMOTE_HTTP_TIMEOUT"
    assert raised.value.request_id == "poll-timeout-01"
    assert raised.value.retryable is True
