"""Synchronous mTLS HTTP client for a future DSNNML Worker daemon.

The client deliberately performs no automatic network retry.  A lost claim
response is ambiguous and must be recovered by replaying the same Worker poll
or reconciling an assigned attempt; status replay remains explicitly driven by
the Worker receipt log implemented in R4.3.
"""

from __future__ import annotations

import math
import re
import ssl
import typing as _typing
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from dsnnml.service.remote_execution_protocol import (
    RemoteNodeCancelRequest,
    RemoteNodeStatus,
    RemoteNodeTask,
)
from dsnnml.service.remote_execution_repository import (
    RemoteAttemptRecord,
    RemoteWorkerRecord,
)

_REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_MAX_RESPONSE_BYTES = 1024 * 1024


class RemoteTransportError(RuntimeError):
    """Stable client-side transport or server error."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: _typing.Union[int, None] = None,
        request_id: str = "",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.request_id = request_id
        self.retryable = retryable


@dataclass(frozen=True)
class RemoteRegistrationAcknowledgement:
    worker: RemoteWorkerRecord
    heartbeat_seconds: int
    minimum_claim_wait_seconds: int
    maximum_claim_wait_seconds: int
    server_time: str
    request_id: str


@dataclass(frozen=True)
class RemoteClaim:
    task: RemoteNodeTask
    task_fingerprint: str
    assigned_worker_id: str
    claim_expires_at: str
    server_time: str
    request_id: str


@dataclass(frozen=True)
class RemoteStatusAcknowledgement:
    accepted_sequence: int
    state: str
    pending_cancel: _typing.Union[RemoteNodeCancelRequest, None]
    server_time: str
    request_id: str


class RemoteExecutionHTTPClient:
    """Worker-facing client with production mTLS configuration by default."""

    def __init__(
        self,
        base_url: str,
        *,
        worker_id: str,
        ca_bundle: _typing.Union[str, Path],
        certificate: _typing.Union[str, Path],
        private_key: _typing.Union[str, Path],
        connect_timeout_seconds: float = 5.0,
        read_margin_seconds: float = 5.0,
    ) -> None:
        self._validate_base_url(base_url)
        ca_path = self._existing_file("ca_bundle", ca_bundle)
        certificate_path = self._existing_file("certificate", certificate)
        private_key_path = self._existing_file("private_key", private_key)
        context = ssl.create_default_context(cafile=str(ca_path))
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(
            certfile=str(certificate_path),
            keyfile=str(private_key_path),
        )
        self._initialize(
            base_url=base_url,
            worker_id=worker_id,
            connect_timeout_seconds=connect_timeout_seconds,
            read_margin_seconds=read_margin_seconds,
            client=httpx.Client(base_url=base_url, verify=context),
        )

    @classmethod
    def for_test(
        cls,
        base_url: str,
        *,
        worker_id: str,
        transport: httpx.BaseTransport,
        connect_timeout_seconds: float = 5.0,
        read_margin_seconds: float = 5.0,
    ) -> RemoteExecutionHTTPClient:
        """Build a client around MockTransport without weakening production init."""
        cls._validate_base_url(base_url)
        instance = cls.__new__(cls)
        instance._initialize(
            base_url=base_url,
            worker_id=worker_id,
            connect_timeout_seconds=connect_timeout_seconds,
            read_margin_seconds=read_margin_seconds,
            client=httpx.Client(base_url=base_url, transport=transport),
        )
        return instance

    def _initialize(
        self,
        *,
        base_url: str,
        worker_id: str,
        connect_timeout_seconds: float,
        read_margin_seconds: float,
        client: httpx.Client,
    ) -> None:
        if not isinstance(worker_id, str) or not worker_id.strip():
            client.close()
            raise ValueError("remote HTTP client worker_id is required")
        for name, value in {
            "connect_timeout_seconds": connect_timeout_seconds,
            "read_margin_seconds": read_margin_seconds,
        }.items():
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or value <= 0 or not math.isfinite(value)):
                client.close()
                raise ValueError(f"remote HTTP client {name} must be finite and positive")
        self.base_url = base_url.rstrip("/")
        self.worker_id = worker_id
        self.connect_timeout_seconds = float(connect_timeout_seconds)
        self.read_margin_seconds = float(read_margin_seconds)
        self._client = client

    @staticmethod
    def _validate_base_url(base_url: str) -> None:
        if not isinstance(base_url, str):
            raise TypeError("remote HTTP client base_url must be a string")
        parsed = urlsplit(base_url)
        if parsed.scheme.lower() != "https" or not parsed.hostname:
            raise ValueError("remote HTTP client base_url must use https")
        if parsed.query or parsed.fragment:
            raise ValueError("remote HTTP client base_url cannot contain query or fragment")

    @staticmethod
    def _existing_file(name: str, value: _typing.Union[str, Path]) -> Path:
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f"remote HTTP client {name} does not exist: {path}")
        return path

    @staticmethod
    def _request_id(value: _typing.Union[str, None]) -> str:
        selected = value or uuid.uuid4().hex
        if _REQUEST_ID.fullmatch(selected) is None:
            raise ValueError("remote HTTP request_id is invalid")
        return selected

    def _timeout(self, read_seconds: _typing.Union[float, None] = None) -> httpx.Timeout:
        read_timeout = (
            self.connect_timeout_seconds if read_seconds is None else float(read_seconds)
        )
        return httpx.Timeout(
            connect=self.connect_timeout_seconds,
            read=read_timeout,
            write=self.connect_timeout_seconds,
            pool=self.connect_timeout_seconds,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: _typing.Union[_typing.Dict[str, Any], None] = None,
        params: _typing.Union[_typing.Dict[str, Any], None] = None,
        request_id: _typing.Union[str, None] = None,
        read_timeout_seconds: _typing.Union[float, None] = None,
    ) -> httpx.Response:
        selected_request_id = self._request_id(request_id)
        try:
            response = self._client.request(
                method,
                path,
                json=payload,
                params=params,
                headers={"X-Request-ID": selected_request_id},
                timeout=self._timeout(read_timeout_seconds),
            )
        except httpx.TimeoutException as exc:
            raise RemoteTransportError(
                "REMOTE_HTTP_TIMEOUT",
                "remote control request timed out",
                request_id=selected_request_id,
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise RemoteTransportError(
                "REMOTE_HTTP_UNAVAILABLE",
                "remote control request failed before a response was accepted",
                request_id=selected_request_id,
                retryable=True,
            ) from exc
        response_request_id = response.headers.get("x-request-id", selected_request_id)
        if len(response.content) > _MAX_RESPONSE_BYTES:
            raise RemoteTransportError(
                "REMOTE_HTTP_RESPONSE_TOO_LARGE",
                "remote control response exceeds the 1 MiB limit",
                status_code=response.status_code,
                request_id=response_request_id,
            )
        if response.status_code >= 400:
            self._raise_server_error(response, response_request_id)
        return response

    @staticmethod
    def _raise_server_error(response: httpx.Response, request_id: str) -> None:
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        if not isinstance(error, dict):
            error = {}
        code = str(error.get("code") or f"REMOTE_HTTP_{response.status_code}")
        message = str(error.get("message") or "remote control request was rejected")
        retryable = bool(error.get("retryable", response.status_code >= 500))
        raise RemoteTransportError(
            code,
            message,
            status_code=response.status_code,
            request_id=request_id,
            retryable=retryable,
        )

    @staticmethod
    def _json_object(response: httpx.Response) -> _typing.Dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise RemoteTransportError(
                "REMOTE_HTTP_RESPONSE_INVALID",
                "remote control response is not valid JSON",
                status_code=response.status_code,
                request_id=response.headers.get("x-request-id", ""),
            ) from exc
        if not isinstance(payload, dict):
            raise RemoteTransportError(
                "REMOTE_HTTP_RESPONSE_INVALID",
                "remote control response must be a JSON object",
                status_code=response.status_code,
                request_id=response.headers.get("x-request-id", ""),
            )
        return payload

    @staticmethod
    def _worker(raw: _typing.Dict[str, Any]) -> RemoteWorkerRecord:
        return RemoteWorkerRecord(
            worker_id=str(raw["worker_id"]),
            service_identity=str(raw["service_identity"]),
            capabilities=tuple(raw["capabilities"]),
            cpu_cores=int(raw["cpu_cores"]),
            memory_mb=int(raw["memory_mb"]),
            accelerator_kind=str(raw["accelerator_kind"]),
            accelerator_count=int(raw["accelerator_count"]),
            max_slots=int(raw["max_slots"]),
            available_slots=int(raw["available_slots"]),
            last_seen_at=str(raw["last_seen_at"]),
        )

    def register_worker(
        self,
        *,
        runtime_version: str,
        capabilities: _typing.Tuple[str, ...],
        cpu_cores: int,
        memory_mb: int,
        accelerator_kind: str = "",
        accelerator_count: int = 0,
        max_slots: int = 1,
        available_slots: int = 1,
        request_id: _typing.Union[str, None] = None,
    ) -> RemoteRegistrationAcknowledgement:
        response = self._request(
            "PUT",
            f"/internal/remote/v1/workers/{self.worker_id}",
            payload={
                "runtime_version": runtime_version,
                "capabilities": list(capabilities),
                "cpu_cores": cpu_cores,
                "memory_mb": memory_mb,
                "accelerator_kind": accelerator_kind,
                "accelerator_count": accelerator_count,
                "max_slots": max_slots,
                "available_slots": available_slots,
            },
            request_id=request_id,
        )
        body = self._json_object(response)
        wait = body["claim_wait_seconds"]
        return RemoteRegistrationAcknowledgement(
            worker=self._worker(body["worker"]),
            heartbeat_seconds=int(body["heartbeat_seconds"]),
            minimum_claim_wait_seconds=int(wait["minimum"]),
            maximum_claim_wait_seconds=int(wait["maximum"]),
            server_time=str(body["server_time"]),
            request_id=str(body["request_id"]),
        )

    def poll_claim(
        self,
        *,
        capabilities: _typing.Tuple[str, ...],
        available_slots: int,
        wait_seconds: int = 20,
        claim_seconds: int = 10,
        request_id: _typing.Union[str, None] = None,
    ) -> _typing.Union[RemoteClaim, None]:
        response = self._request(
            "POST",
            "/internal/remote/v1/claims:poll",
            payload={
                "worker_id": self.worker_id,
                "capabilities": list(capabilities),
                "available_slots": available_slots,
                "wait_seconds": wait_seconds,
                "claim_seconds": claim_seconds,
            },
            request_id=request_id,
            read_timeout_seconds=wait_seconds + self.read_margin_seconds,
        )
        if response.status_code == 204:
            return None
        body = self._json_object(response)
        return RemoteClaim(
            task=RemoteNodeTask.from_dict(body["task"]),
            task_fingerprint=str(body["task_fingerprint"]),
            assigned_worker_id=str(body["assigned_worker_id"]),
            claim_expires_at=str(body["claim_expires_at"]),
            server_time=str(body["server_time"]),
            request_id=str(body["request_id"]),
        )

    def report_status(
        self,
        status: RemoteNodeStatus,
        *,
        request_id: _typing.Union[str, None] = None,
    ) -> RemoteStatusAcknowledgement:
        status.validate()
        response = self._request(
            "PUT",
            (
                "/internal/remote/v1/attempts/"
                f"{status.execution_id}/{status.attempt}/status"
            ),
            payload=status.to_dict(),
            params={"worker_id": self.worker_id},
            request_id=request_id,
        )
        body = self._json_object(response)
        raw_cancel = body.get("pending_cancel")
        return RemoteStatusAcknowledgement(
            accepted_sequence=int(body["accepted_sequence"]),
            state=str(body["state"]),
            pending_cancel=(
                RemoteNodeCancelRequest.from_dict(raw_cancel)
                if raw_cancel is not None
                else None
            ),
            server_time=str(body["server_time"]),
            request_id=str(body["request_id"]),
        )

    def get_attempt(
        self,
        execution_id: str,
        attempt: int,
        *,
        request_id: _typing.Union[str, None] = None,
    ) -> RemoteAttemptRecord:
        response = self._request(
            "GET",
            f"/internal/remote/v1/attempts/{execution_id}/{attempt}",
            params={"worker_id": self.worker_id},
            request_id=request_id,
        )
        body = self._json_object(response)
        raw = body["attempt"]
        raw_cancel = raw.get("pending_cancel")
        return RemoteAttemptRecord(
            task=RemoteNodeTask.from_dict(raw["task"]),
            task_fingerprint=str(raw["task_fingerprint"]),
            latest_status=RemoteNodeStatus.from_dict(raw["latest_status"]),
            assigned_worker_id=str(raw["assigned_worker_id"]),
            claim_expires_at=str(raw["claim_expires_at"]),
            lease_expires_at=str(raw["lease_expires_at"]),
            pending_cancel=(
                RemoteNodeCancelRequest.from_dict(raw_cancel)
                if raw_cancel is not None
                else None
            ),
            terminal=bool(raw["terminal"]),
        )

    def acknowledge_cancel(
        self,
        cancel_id: str,
        *,
        request_id: _typing.Union[str, None] = None,
    ) -> RemoteNodeCancelRequest:
        response = self._request(
            "PUT",
            f"/internal/remote/v1/cancellations/{cancel_id}:ack",
            payload={"worker_id": self.worker_id},
            request_id=request_id,
        )
        body = self._json_object(response)
        return RemoteNodeCancelRequest.from_dict(body["cancel"])

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> RemoteExecutionHTTPClient:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        del exc_type, exc_value, traceback
        self.close()
