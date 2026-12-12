"""Private HTTP adapter for the durable remote-execution ledger.

The application created here is intentionally separate from the public
training control-plane application.  It has no OpenAPI or documentation
routes and it never derives Worker identity from HTTP headers.  A TLS server
or trusted local proxy must validate the client certificate and inject a
``VerifiedMTLSPeer`` object into the ASGI scope before a request reaches this
application.

R4.2 provides transport and authentication boundaries only.  It does not
start a Worker daemon or register a production ``remote`` node executor.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import typing as _typing
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any, Mapping, Protocol

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from dsnnml.service.remote_execution_protocol import RemoteNodeStatus
from dsnnml.service.remote_execution_repository import (
    RemoteAttemptRecord,
    RemoteExecutionRepository,
    RemoteRepositoryConflictError,
    RemoteRepositoryNotFoundError,
    RemoteWorkerAuthorizationError,
    RemoteWorkerRecord,
)
from dsnnml.service.remote_metrics import RemoteControlMetrics, remote_operation

VERIFIED_MTLS_PEER_SCOPE_KEY = "dsnnml.verified_mtls_peer"
REMOTE_HTTP_MAX_MESSAGE_BYTES = 1024 * 1024

_CERTIFICATE_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_WORKER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}")


def _server_time() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class VerifiedMTLSPeer:
    """Identity injected only after the transport verifies a client certificate."""

    service_identity: str
    certificate_sha256: str

    def validate(self) -> None:
        if not isinstance(self.service_identity, str) or not self.service_identity.strip():
            raise ValueError("verified mTLS service identity is required")
        if _CERTIFICATE_SHA256.fullmatch(self.certificate_sha256) is None:
            raise ValueError("verified mTLS certificate fingerprint is invalid")


@dataclass(frozen=True)
class RemoteWorkerGrant:
    """Deployment-owned limits for one certificate service identity."""

    worker_id_prefixes: _typing.Tuple[str, ...]
    capabilities: _typing.FrozenSet[str]
    max_cpu_cores: int
    max_memory_mb: int
    accelerator_kinds: _typing.FrozenSet[str] = frozenset({""})
    max_accelerator_count: int = 0
    max_slots: int = 1
    certificate_sha256_allowlist: _typing.FrozenSet[str] = frozenset()

    def validate(self) -> None:
        if not self.worker_id_prefixes or any(
            not isinstance(prefix, str) or not prefix
            for prefix in self.worker_id_prefixes
        ):
            raise ValueError("remote Worker grant requires worker_id_prefixes")
        if any(
            not isinstance(item, str) or _WORKER_ID.fullmatch(item) is None
            for item in self.capabilities
        ):
            raise ValueError("remote Worker grant capabilities are invalid")
        for name, value in {
            "max_cpu_cores": self.max_cpu_cores,
            "max_memory_mb": self.max_memory_mb,
            "max_slots": self.max_slots,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"remote Worker grant {name} must be positive")
        if (
            not isinstance(self.max_accelerator_count, int)
            or isinstance(self.max_accelerator_count, bool)
            or self.max_accelerator_count < 0
        ):
            raise ValueError(
                "remote Worker grant max_accelerator_count must be nonnegative"
            )
        if any(not isinstance(item, str) for item in self.accelerator_kinds):
            raise ValueError("remote Worker grant accelerator_kinds are invalid")
        if any(
            not isinstance(item, str) or _CERTIFICATE_SHA256.fullmatch(item) is None
            for item in self.certificate_sha256_allowlist
        ):
            raise ValueError(
                "remote Worker grant certificate SHA-256 allowlist is invalid"
            )


class RemoteWorkerAuthorizer(Protocol):
    """Authorize one certificate identity against a Worker declaration."""

    def authorize(
        self,
        peer: VerifiedMTLSPeer,
        *,
        worker_id: str,
        capabilities: _typing.Tuple[str, ...],
        cpu_cores: int,
        memory_mb: int,
        accelerator_kind: str,
        accelerator_count: int,
        max_slots: int,
    ) -> None:
        ...


class DenyAllRemoteWorkerAuthorizer:
    """Secure default used until deployment supplies an explicit grant map."""

    def authorize(
        self,
        peer: VerifiedMTLSPeer,
        *,
        worker_id: str,
        capabilities: _typing.Tuple[str, ...],
        cpu_cores: int,
        memory_mb: int,
        accelerator_kind: str,
        accelerator_count: int,
        max_slots: int,
    ) -> None:
        del peer, worker_id, capabilities, cpu_cores, memory_mb
        del accelerator_kind, accelerator_count, max_slots
        raise RemoteWorkerAuthorizationError(
            "remote Worker identity has no configured authorization grant"
        )


class StaticRemoteWorkerAuthorizer:
    """Immutable identity-to-capacity policy suitable for deployment config."""

    def __init__(self, grants: Mapping[str, RemoteWorkerGrant]) -> None:
        self._grants = dict(grants)
        if not self._grants:
            raise ValueError("remote Worker authorization grants cannot be empty")
        for identity, grant in self._grants.items():
            if not isinstance(identity, str) or not identity.strip():
                raise ValueError("remote Worker grant identity is invalid")
            grant.validate()

    def authorize(
        self,
        peer: VerifiedMTLSPeer,
        *,
        worker_id: str,
        capabilities: _typing.Tuple[str, ...],
        cpu_cores: int,
        memory_mb: int,
        accelerator_kind: str,
        accelerator_count: int,
        max_slots: int,
    ) -> None:
        grant = self._grants.get(peer.service_identity)
        if grant is None:
            raise RemoteWorkerAuthorizationError(
                "remote Worker service identity is not authorized"
            )
        if (
            grant.certificate_sha256_allowlist
            and peer.certificate_sha256.lower()
            not in {
                fingerprint.lower()
                for fingerprint in grant.certificate_sha256_allowlist
            }
        ):
            raise RemoteWorkerAuthorizationError(
                "remote Worker certificate fingerprint is not authorized"
            )
        if not any(worker_id.startswith(prefix) for prefix in grant.worker_id_prefixes):
            raise RemoteWorkerAuthorizationError(
                "remote Worker id is outside the authorized instance pool"
            )
        if not set(capabilities).issubset(grant.capabilities):
            raise RemoteWorkerAuthorizationError(
                "remote Worker declared unauthorized capabilities"
            )
        if cpu_cores > grant.max_cpu_cores or memory_mb > grant.max_memory_mb:
            raise RemoteWorkerAuthorizationError(
                "remote Worker declared resources above its authorization grant"
            )
        if max_slots > grant.max_slots:
            raise RemoteWorkerAuthorizationError(
                "remote Worker declared slots above its authorization grant"
            )
        if accelerator_kind not in grant.accelerator_kinds:
            raise RemoteWorkerAuthorizationError(
                "remote Worker accelerator kind is not authorized"
            )
        if accelerator_count > grant.max_accelerator_count:
            raise RemoteWorkerAuthorizationError(
                "remote Worker accelerator count exceeds its authorization grant"
            )


class InternalRemoteHTTPError(Exception):
    """Stable private-transport error without leaking implementation details."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable


def _worker_payload(worker: RemoteWorkerRecord) -> _typing.Dict[str, Any]:
    return {
        "worker_id": worker.worker_id,
        "service_identity": worker.service_identity,
        "capabilities": list(worker.capabilities),
        "cpu_cores": worker.cpu_cores,
        "memory_mb": worker.memory_mb,
        "accelerator_kind": worker.accelerator_kind,
        "accelerator_count": worker.accelerator_count,
        "max_slots": worker.max_slots,
        "available_slots": worker.available_slots,
        "last_seen_at": worker.last_seen_at,
    }


def _attempt_payload(record: RemoteAttemptRecord) -> _typing.Dict[str, Any]:
    return {
        "task": record.task.to_dict(),
        "task_fingerprint": record.task_fingerprint,
        "latest_status": record.latest_status.to_dict(),
        "assigned_worker_id": record.assigned_worker_id,
        "claim_expires_at": record.claim_expires_at,
        "lease_expires_at": record.lease_expires_at,
        "pending_cancel": (
            record.pending_cancel.to_dict() if record.pending_cancel is not None else None
        ),
        "terminal": record.terminal,
    }


def _require_int(
    body: _typing.Dict[str, Any],
    name: str,
    *,
    minimum: int,
    maximum: _typing.Union[int, None] = None,
) -> int:
    value = body.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise InternalRemoteHTTPError(
            422,
            "REMOTE_REQUEST_INVALID",
            f"{name} must be an integer greater than or equal to {minimum}",
        )
    if maximum is not None and value > maximum:
        raise InternalRemoteHTTPError(
            422,
            "REMOTE_REQUEST_INVALID",
            f"{name} must be less than or equal to {maximum}",
        )
    return value


def _require_string(body: _typing.Dict[str, Any], name: str, *, maximum: int = 255) -> str:
    value = body.get(name)
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise InternalRemoteHTTPError(
            422,
            "REMOTE_REQUEST_INVALID",
            f"{name} must be a non-empty string of at most {maximum} characters",
        )
    return value


def _require_capabilities(body: _typing.Dict[str, Any]) -> _typing.Tuple[str, ...]:
    raw = body.get("capabilities")
    if not isinstance(raw, list) or any(
        not isinstance(item, str) or _WORKER_ID.fullmatch(item) is None
        for item in raw
    ):
        raise InternalRemoteHTTPError(
            422,
            "REMOTE_REQUEST_INVALID",
            "capabilities must be an array of valid component names",
        )
    if len(set(raw)) != len(raw):
        raise InternalRemoteHTTPError(
            422,
            "REMOTE_REQUEST_INVALID",
            "capabilities cannot contain duplicates",
        )
    return tuple(sorted(raw))


async def _json_object(request: Request) -> _typing.Dict[str, Any]:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            declared_length = int(content_length)
        except ValueError as exc:
            raise InternalRemoteHTTPError(
                400,
                "REMOTE_CONTENT_LENGTH_INVALID",
                "Content-Length must be an integer",
            ) from exc
        if declared_length > REMOTE_HTTP_MAX_MESSAGE_BYTES:
            raise InternalRemoteHTTPError(
                413,
                "REMOTE_MESSAGE_TOO_LARGE",
                "remote control message exceeds the 1 MiB limit",
            )
    raw = await request.body()
    if len(raw) > REMOTE_HTTP_MAX_MESSAGE_BYTES:
        raise InternalRemoteHTTPError(
            413,
            "REMOTE_MESSAGE_TOO_LARGE",
            "remote control message exceeds the 1 MiB limit",
        )
    try:
        body = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InternalRemoteHTTPError(
            400,
            "REMOTE_JSON_INVALID",
            "remote control message must be valid UTF-8 JSON",
        ) from exc
    if not isinstance(body, dict):
        raise InternalRemoteHTTPError(
            422,
            "REMOTE_REQUEST_INVALID",
            "remote control message must be a JSON object",
        )
    return body


def _peer(request: Request) -> VerifiedMTLSPeer:
    peer = request.scope.get(VERIFIED_MTLS_PEER_SCOPE_KEY)
    if type(peer) is not VerifiedMTLSPeer:
        raise InternalRemoteHTTPError(
            401,
            "REMOTE_MTLS_REQUIRED",
            "a verified mTLS client identity is required",
        )
    try:
        peer.validate()
    except ValueError as exc:
        raise InternalRemoteHTTPError(
            401,
            "REMOTE_MTLS_IDENTITY_INVALID",
            "the verified mTLS client identity is invalid",
        ) from exc
    return peer


async def _repository_call(function, *args, **kwargs):
    try:
        return await run_in_threadpool(partial(function, *args, **kwargs))
    except RemoteWorkerAuthorizationError as exc:
        raise InternalRemoteHTTPError(
            403,
            "REMOTE_WORKER_FORBIDDEN",
            str(exc),
        ) from exc
    except RemoteRepositoryNotFoundError as exc:
        raise InternalRemoteHTTPError(
            404,
            "REMOTE_RESOURCE_NOT_FOUND",
            str(exc),
        ) from exc
    except RemoteRepositoryConflictError as exc:
        raise InternalRemoteHTTPError(
            409,
            "REMOTE_LEDGER_CONFLICT",
            str(exc),
        ) from exc
    except (TypeError, ValueError) as exc:
        raise InternalRemoteHTTPError(
            422,
            "REMOTE_REQUEST_INVALID",
            str(exc),
        ) from exc


async def _timed_repository_call(
    metrics: RemoteControlMetrics,
    operation: str,
    function,
    *args,
    **kwargs,
):
    started = time.perf_counter()
    try:
        return await _repository_call(function, *args, **kwargs)
    finally:
        metrics.observe_ledger(operation, time.perf_counter() - started)


def create_internal_remote_app(
    repository: RemoteExecutionRepository,
    *,
    authorizer: _typing.Union[RemoteWorkerAuthorizer, None] = None,
    heartbeat_seconds: int = 20,
    claim_poll_interval_seconds: float = 0.1,
    metrics: _typing.Union[RemoteControlMetrics, None] = None,
    observer_identities: _typing.FrozenSet[str] = frozenset(),
) -> FastAPI:
    """Create an isolated, private remote-control application.

    The caller must serve this application on an internal listener and inject
    ``VerifiedMTLSPeer`` only after TLS certificate verification.  The public
    DSNNML ``create_app()`` never mounts this application.
    """
    if not isinstance(repository, RemoteExecutionRepository):
        raise TypeError("remote HTTP adapter requires RemoteExecutionRepository")
    if not isinstance(heartbeat_seconds, int) or heartbeat_seconds < 1:
        raise ValueError("remote heartbeat_seconds must be positive")
    if not 0 < claim_poll_interval_seconds <= 1:
        raise ValueError("remote claim_poll_interval_seconds must be in (0, 1]")
    if any(
        not isinstance(identity, str) or not identity.startswith("spiffe://")
        for identity in observer_identities
    ):
        raise ValueError("remote observer identities must be SPIFFE identities")
    selected_authorizer = authorizer or DenyAllRemoteWorkerAuthorizer()
    selected_metrics = metrics or RemoteControlMetrics()

    app = FastAPI(
        title="DSNNML internal remote execution",
        version="1",
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
    )
    app.state.remote_repository = repository
    app.state.remote_metrics = selected_metrics

    @app.middleware("http")
    async def request_correlation(request: Request, call_next):
        started = time.perf_counter()
        supplied = request.headers.get("x-request-id", "")
        request_id = supplied if _REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex
        request.state.request_id = request_id
        try:
            response = await call_next(request)
        except Exception:
            selected_metrics.record_request(
                remote_operation(request.method, request.url.path),
                500,
            )
            raise
        selected_metrics.record_request(
            remote_operation(request.method, request.url.path),
            response.status_code,
        )
        response.headers["X-Request-ID"] = request_id
        response.headers["Cache-Control"] = "no-store"
        response.headers["Server-Timing"] = (
            f'app;dur={(time.perf_counter() - started) * 1000:.3f}'
        )
        return response

    @app.exception_handler(InternalRemoteHTTPError)
    async def internal_error_handler(
        request: Request,
        exc: InternalRemoteHTTPError,
    ) -> JSONResponse:
        selected_metrics.record_error(exc.code)
        request_id = getattr(request.state, "request_id", uuid.uuid4().hex)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "request_id": request_id,
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "retryable": exc.retryable,
                },
            },
        )

    async def authorized_worker(
        request: Request,
        worker_id: str,
    ) -> _typing.Tuple[VerifiedMTLSPeer, RemoteWorkerRecord]:
        peer = _peer(request)
        worker = await _repository_call(repository.get_worker, worker_id)
        if worker is None:
            raise InternalRemoteHTTPError(
                404,
                "REMOTE_WORKER_NOT_FOUND",
                f"remote Worker not found: {worker_id}",
            )
        if worker.service_identity != peer.service_identity:
            raise InternalRemoteHTTPError(
                403,
                "REMOTE_WORKER_FORBIDDEN",
                "remote Worker belongs to a different service identity",
            )
        try:
            selected_authorizer.authorize(
                peer,
                worker_id=worker.worker_id,
                capabilities=worker.capabilities,
                cpu_cores=worker.cpu_cores,
                memory_mb=worker.memory_mb,
                accelerator_kind=worker.accelerator_kind,
                accelerator_count=worker.accelerator_count,
                max_slots=worker.max_slots,
            )
        except RemoteWorkerAuthorizationError as exc:
            raise InternalRemoteHTTPError(
                403,
                "REMOTE_WORKER_FORBIDDEN",
                str(exc),
            ) from exc
        return peer, worker

    @app.get("/internal/remote/v1/metrics")
    async def get_metrics(request: Request) -> Response:
        peer = _peer(request)
        if peer.service_identity not in observer_identities:
            raise InternalRemoteHTTPError(
                403,
                "REMOTE_OBSERVER_FORBIDDEN",
                "the mTLS identity is not authorized to read remote metrics",
            )
        snapshot = await _repository_call(
            repository.metrics_snapshot,
            worker_stale_seconds=heartbeat_seconds * 3,
        )
        return Response(
            selected_metrics.render_prometheus(snapshot),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.put("/internal/remote/v1/workers/{worker_id}")
    async def register_worker(worker_id: str, request: Request) -> JSONResponse:
        peer = _peer(request)
        if _WORKER_ID.fullmatch(worker_id) is None:
            raise InternalRemoteHTTPError(
                422,
                "REMOTE_REQUEST_INVALID",
                "worker_id is invalid",
            )
        body = await _json_object(request)
        _require_string(body, "runtime_version", maximum=128)
        capabilities = _require_capabilities(body)
        cpu_cores = _require_int(body, "cpu_cores", minimum=1)
        memory_mb = _require_int(body, "memory_mb", minimum=1)
        accelerator_kind = body.get("accelerator_kind", "")
        if not isinstance(accelerator_kind, str) or len(accelerator_kind) > 128:
            raise InternalRemoteHTTPError(
                422,
                "REMOTE_REQUEST_INVALID",
                "accelerator_kind must be a string of at most 128 characters",
            )
        accelerator_count = _require_int(body, "accelerator_count", minimum=0)
        max_slots = _require_int(body, "max_slots", minimum=1)
        available_slots = _require_int(body, "available_slots", minimum=0)
        try:
            selected_authorizer.authorize(
                peer,
                worker_id=worker_id,
                capabilities=capabilities,
                cpu_cores=cpu_cores,
                memory_mb=memory_mb,
                accelerator_kind=accelerator_kind,
                accelerator_count=accelerator_count,
                max_slots=max_slots,
            )
        except RemoteWorkerAuthorizationError as exc:
            raise InternalRemoteHTTPError(
                403,
                "REMOTE_WORKER_FORBIDDEN",
                str(exc),
            ) from exc
        worker = await _timed_repository_call(
            selected_metrics,
            "register",
            repository.register_worker,
            worker_id=worker_id,
            service_identity=peer.service_identity,
            capabilities=capabilities,
            cpu_cores=cpu_cores,
            memory_mb=memory_mb,
            accelerator_kind=accelerator_kind,
            accelerator_count=accelerator_count,
            max_slots=max_slots,
            available_slots=available_slots,
        )
        return JSONResponse(
            {
                "request_id": request.state.request_id,
                "worker": _worker_payload(worker),
                "heartbeat_seconds": heartbeat_seconds,
                "claim_wait_seconds": {"minimum": 1, "maximum": 30},
                "server_time": _server_time(),
            }
        )

    @app.post("/internal/remote/v1/claims:poll")
    async def poll_claim(request: Request) -> Response:
        body = await _json_object(request)
        worker_id = _require_string(body, "worker_id")
        peer, worker = await authorized_worker(request, worker_id)
        capabilities = _require_capabilities(body)
        if capabilities != worker.capabilities:
            raise InternalRemoteHTTPError(
                409,
                "REMOTE_WORKER_DECLARATION_STALE",
                "claim capabilities differ from the registered Worker declaration",
            )
        free_slots = _require_int(
            body,
            "available_slots",
            minimum=0,
            maximum=worker.max_slots,
        )
        wait_seconds = _require_int(
            body,
            "wait_seconds",
            minimum=1,
            maximum=30,
        )
        claim_seconds = _require_int(
            body,
            "claim_seconds",
            minimum=1,
            maximum=30,
        )
        if free_slots == 0:
            return Response(status_code=204)

        deadline = time.monotonic() + wait_seconds
        while True:
            record = await _timed_repository_call(
                selected_metrics,
                "claim",
                repository.claim_next,
                worker_id=worker_id,
                service_identity=peer.service_identity,
                claim_seconds=claim_seconds,
            )
            if record is not None:
                return JSONResponse(
                    {
                        "request_id": request.state.request_id,
                        "task": record.task.to_dict(),
                        "task_fingerprint": record.task_fingerprint,
                        "assigned_worker_id": record.assigned_worker_id,
                        "claim_expires_at": record.claim_expires_at,
                        "server_time": _server_time(),
                    }
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return Response(status_code=204)
            await asyncio.sleep(min(claim_poll_interval_seconds, remaining))

    @app.put(
        "/internal/remote/v1/attempts/{execution_id}/{attempt}/status"
    )
    async def report_status(
        execution_id: str,
        attempt: int,
        request: Request,
    ) -> JSONResponse:
        worker_id = request.query_params.get("worker_id", "")
        peer, _worker = await authorized_worker(request, worker_id)
        body = await _json_object(request)
        try:
            status = RemoteNodeStatus.from_dict(body)
        except (TypeError, ValueError) as exc:
            raise InternalRemoteHTTPError(
                422,
                "REMOTE_REQUEST_INVALID",
                str(exc),
            ) from exc
        if status.execution_id != execution_id or status.attempt != attempt:
            raise InternalRemoteHTTPError(
                422,
                "REMOTE_ATTEMPT_PATH_MISMATCH",
                "status identity does not match the attempt path",
            )
        record = await _timed_repository_call(
            selected_metrics,
            "status",
            repository.record_worker_status,
            status,
            reporting_worker_id=worker_id,
            service_identity=peer.service_identity,
        )
        return JSONResponse(
            {
                "request_id": request.state.request_id,
                "accepted_sequence": record.latest_status.sequence,
                "state": record.latest_status.state.value,
                "pending_cancel": (
                    record.pending_cancel.to_dict()
                    if record.pending_cancel is not None
                    else None
                ),
                "server_time": _server_time(),
            }
        )

    @app.get("/internal/remote/v1/attempts/{execution_id}/{attempt}")
    async def get_attempt(
        execution_id: str,
        attempt: int,
        request: Request,
    ) -> JSONResponse:
        worker_id = request.query_params.get("worker_id", "")
        await authorized_worker(request, worker_id)
        record = await _timed_repository_call(
            selected_metrics,
            "attempt",
            repository.get_attempt,
            execution_id,
            attempt,
        )
        if record is None:
            raise InternalRemoteHTTPError(
                404,
                "REMOTE_ATTEMPT_NOT_FOUND",
                f"remote attempt not found: {execution_id} attempt {attempt}",
            )
        if record.assigned_worker_id != worker_id:
            raise InternalRemoteHTTPError(
                403,
                "REMOTE_ATTEMPT_FORBIDDEN",
                "remote attempt is not assigned to this Worker",
            )
        return JSONResponse(
            {
                "request_id": request.state.request_id,
                "attempt": _attempt_payload(record),
                "server_time": _server_time(),
            }
        )

    @app.put("/internal/remote/v1/cancellations/{cancel_id}:ack")
    async def acknowledge_cancel(cancel_id: str, request: Request) -> JSONResponse:
        body = await _json_object(request)
        worker_id = _require_string(body, "worker_id")
        peer, _worker = await authorized_worker(request, worker_id)
        cancel = await _timed_repository_call(
            selected_metrics,
            "cancel",
            repository.acknowledge_cancel,
            cancel_id,
            worker_id=worker_id,
            service_identity=peer.service_identity,
        )
        return JSONResponse(
            {
                "request_id": request.state.request_id,
                "cancel": cancel.to_dict(),
                "server_time": _server_time(),
            }
        )

    return app
