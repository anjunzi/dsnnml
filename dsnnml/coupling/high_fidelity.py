"""Bounded HTTP bridge to a registered external steady high-dimensional model.

This module implements ``dsnnml-steady-model-v1``; an existing CFD application
needs a bridge implementing this protocol.  A successful protocol check proves
communication and identity binding, never physical accuracy or ROM eligibility.
Registrations and bearer-token environment names belong to server configuration,
not to a public solve request.  Mutating requests are never automatically retried.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.parse import urlsplit

import httpx
import numpy as np

from .solver_group import Evaluation, PortSpec

PROTOCOL_VERSION = "dsnnml-steady-model-v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_IDENTITY_FIELDS = (
    "model_id", "model_version", "solver_name", "solver_version",
    "case_sha256", "mesh_sha256", "source_kind",
)


class HighFidelityError(RuntimeError):
    """Safe diagnostic without URLs, headers, response bodies, or credentials."""

    def __init__(self, code: str, message: str, *, state_unknown: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.state_unknown = state_unknown


@dataclass(frozen=True)
class HighFidelityRegistration:
    """Trusted server-side registration for exactly one model/case/mesh version."""

    base_url: str
    model_id: str
    model_version: str
    solver_name: str
    solver_version: str
    case_sha256: str
    mesh_sha256: str
    inputs: Dict[str, PortSpec]
    outputs: Dict[str, PortSpec]
    state_mode: str = "stateless"
    source_kind: str = "real_solver"
    token_env: Optional[str] = field(default=None, repr=False)
    operation_timeout_seconds: float = 10.0
    recovery_timeout_seconds: float = 5.0
    max_response_bytes: int = 16 * 1024 * 1024
    max_port_elements: int = 1_000_000
    max_clock_skew_seconds: float = 120.0


def registration_report(values: Mapping[str, Any]) -> Dict[str, Any]:
    """Report missing registration evidence without making a network request.

    This is a completeness report; adapter construction performs type/format
    validation.  It deliberately does not treat a source_kind declaration or
    available endpoint as engineering validation.
    """
    required = (
        "base_url", "model_id", "model_version", "solver_name", "solver_version",
        "case_sha256", "mesh_sha256", "inputs", "outputs",
    )
    missing = [name for name in required if name not in values or values[name] is None
               or values[name] == "" or values[name] == {}]
    invalid_hashes = [name for name in ("case_sha256", "mesh_sha256")
                      if name not in missing and not _SHA256.fullmatch(str(values[name]))]
    return {
        "schema_version": PROTOCOL_VERSION,
        "status": "blocked" if missing or invalid_hashes else "registration_complete",
        "missing_fields": missing,
        "invalid_hashes": invalid_hashes,
        "network_checked": False,
        "engineering_validated": False,
        "requires": ["reachable protocol bridge", "actual model invocation evidence",
                     "independent physical validation and acceptance criteria"],
    }


def _positive_number(value: Any, name: str, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HighFidelityError("MODEL_REGISTRATION_INVALID", name + " must be numeric")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise HighFidelityError("MODEL_REGISTRATION_INVALID", name + " must be finite") from exc
    if not math.isfinite(result) or result <= 0.0 or result > maximum:
        raise HighFidelityError("MODEL_REGISTRATION_INVALID", name + " is out of bounds")
    return result


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("non-finite JSON number")


def _finite_json(value: Any, *, depth: int = 0) -> None:
    if depth > 32:
        raise ValueError("JSON nesting is too deep")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
        return
    if isinstance(value, list):
        for child in value:
            _finite_json(child, depth=depth + 1)
        return
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            _finite_json(child, depth=depth + 1)
        return
    raise ValueError("value is not JSON serializable")


def _canonical_sha(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class HighFidelityHTTPAdapter:
    """One model session; not safe for concurrent solves on the same instance.

    A stateful bridge must implement quiescent checkpoint restoration, including
    stopping any timed-out trial.  A stateless bridge also needs ``quiesce`` with
    ``cancel_and_fence`` semantics after an uncertain request, otherwise it stays
    unknown.  This is compensating restoration, not distributed atomic commit.
    """

    def __init__(self, registration: HighFidelityRegistration) -> None:
        self.registration = registration
        self._validate_registration()
        self._identity = {name: getattr(registration, name) for name in _IDENTITY_FIELDS}
        self._session_id = uuid.uuid4().hex
        self._deadline = None  # type: Optional[float]
        self._capabilities = None  # type: Optional[Dict[str, Any]]
        self._used_evaluations = set()
        self._ready_evaluations = set()
        self._uncertain_evaluations = set()
        self._observed_evaluations = 0
        self._state_unknown = False
        self._closed = False
        self._client = httpx.Client(follow_redirects=False, trust_env=False,
                                    limits=httpx.Limits(max_connections=1,
                                                       max_keepalive_connections=1))

    def _validate_registration(self) -> None:
        cfg = self.registration
        for name in _IDENTITY_FIELDS:
            value = getattr(cfg, name)
            if not isinstance(value, str) or not value or len(value) > 256:
                raise HighFidelityError("MODEL_REGISTRATION_INVALID", name + " is required")
        for name in ("case_sha256", "mesh_sha256"):
            if not _SHA256.fullmatch(getattr(cfg, name)):
                raise HighFidelityError("MODEL_REGISTRATION_INVALID", name + " must be SHA-256")
        if cfg.state_mode not in {"stateless", "checkpoint_restore"}:
            raise HighFidelityError("MODEL_REGISTRATION_INVALID", "unsupported state_mode")
        if cfg.source_kind not in {"real_solver", "reference", "simulation"}:
            raise HighFidelityError("MODEL_REGISTRATION_INVALID", "unsupported source_kind")
        try:
            url = urlsplit(cfg.base_url)
            port = url.port
        except (TypeError, ValueError) as exc:
            raise HighFidelityError("MODEL_REGISTRATION_INVALID", "invalid registered endpoint") from exc
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username
                or url.password or url.query or url.fragment or "\\" in cfg.base_url
                or any(ord(c) < 33 for c in cfg.base_url)
                or (port is not None and port <= 0)):
            raise HighFidelityError("MODEL_REGISTRATION_INVALID", "invalid registered endpoint")
        if cfg.token_env is not None and (
                not isinstance(cfg.token_env, str) or not _ENV_NAME.fullmatch(cfg.token_env)):
            raise HighFidelityError("MODEL_REGISTRATION_INVALID", "invalid token environment name")
        _positive_number(cfg.operation_timeout_seconds, "operation_timeout_seconds", 86400)
        _positive_number(cfg.recovery_timeout_seconds, "recovery_timeout_seconds", 3600)
        _positive_number(cfg.max_clock_skew_seconds, "max_clock_skew_seconds", 3600)
        if (isinstance(cfg.max_response_bytes, bool) or not isinstance(cfg.max_response_bytes, int)
                or not 1024 <= cfg.max_response_bytes <= 64 * 1024 * 1024):
            raise HighFidelityError("MODEL_REGISTRATION_INVALID", "invalid max_response_bytes")
        if (isinstance(cfg.max_port_elements, bool) or not isinstance(cfg.max_port_elements, int)
                or not 1 <= cfg.max_port_elements <= 4_000_000):
            raise HighFidelityError("MODEL_REGISTRATION_INVALID", "invalid max_port_elements")
        for label, ports in (("inputs", cfg.inputs), ("outputs", cfg.outputs)):
            if not isinstance(ports, dict) or not ports or len(ports) > 256:
                raise HighFidelityError("MODEL_REGISTRATION_INVALID", label + " must declare ports")
            for name, spec in ports.items():
                if not isinstance(name, str) or not name or len(name) > 128:
                    raise HighFidelityError("MODEL_REGISTRATION_INVALID", "invalid port name")
                if not isinstance(spec, PortSpec) or not isinstance(spec.unit, str) or not spec.unit:
                    raise HighFidelityError("MODEL_REGISTRATION_INVALID", "port unit is required")
                if not isinstance(spec.shape, tuple) or len(spec.shape) > 8:
                    raise HighFidelityError("MODEL_REGISTRATION_INVALID", "port shape must be a tuple")
                elements = 1
                for dim in spec.shape:
                    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
                        raise HighFidelityError("MODEL_REGISTRATION_INVALID", "invalid port dimension")
                    elements *= dim
                if elements > cfg.max_port_elements:
                    raise HighFidelityError("MODEL_REGISTRATION_INVALID", "port exceeds element limit")

    @property
    def state_unknown(self) -> bool:
        return self._state_unknown

    def set_deadline(self, deadline_monotonic: Optional[float]) -> None:
        if deadline_monotonic is not None and not math.isfinite(deadline_monotonic):
            raise ValueError("deadline must be finite")
        self._deadline = deadline_monotonic

    def close(self) -> None:
        self._client.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def _timeout(self, requested: Optional[float] = None, *, recovery: bool = False) -> float:
        if self._closed:
            raise HighFidelityError("MODEL_ADAPTER_CLOSED", "model adapter is closed")
        cfg = self.registration
        timeout = cfg.recovery_timeout_seconds if recovery else cfg.operation_timeout_seconds
        if requested is not None:
            timeout = min(timeout, _positive_number(requested, "timeout_seconds", 86400))
        if self._deadline is not None and not recovery:
            timeout = min(timeout, self._deadline - time.monotonic())
        if timeout <= 0.0:
            raise HighFidelityError("MODEL_DEADLINE_EXCEEDED", "model call has no remaining time")
        return timeout

    def _headers(self, request_id: str) -> Dict[str, str]:
        headers = {"Accept": "application/json", "X-DSNNML-Request-ID": request_id}
        if self.registration.token_env is not None:
            token = os.environ.get(self.registration.token_env)
            if not token or any(ord(c) < 33 or ord(c) > 126 for c in token):
                raise HighFidelityError("MODEL_AUTH_UNAVAILABLE", "registered model credential is unavailable")
            headers["Authorization"] = "Bearer " + token
        return headers

    def _check_identity(self, body: Mapping[str, Any], request_id: str) -> None:
        if body.get("schema_version") != PROTOCOL_VERSION or body.get("request_id") != request_id:
            raise HighFidelityError("MODEL_RESPONSE_IDENTITY_MISMATCH", "model protocol/request identity differs")
        for name, expected in self._identity.items():
            if body.get(name) != expected:
                raise HighFidelityError("MODEL_RESPONSE_IDENTITY_MISMATCH", "model response differs at " + name)

    def _request(self, operation: str, payload: Optional[Mapping[str, Any]] = None,
                 *, timeout: Optional[float] = None, recovery: bool = False) -> Dict[str, Any]:
        budget = self._timeout(timeout, recovery=recovery)
        request_id = uuid.uuid4().hex
        headers = self._headers(request_id)
        envelope = dict(self._identity)
        envelope.update({"schema_version": PROTOCOL_VERSION, "request_id": request_id,
                         "session_id": self._session_id})
        envelope.update(payload or {})
        is_read = operation in {"health", "capabilities"}
        endpoint = self.registration.base_url.rstrip("/") + "/" + operation
        started = time.monotonic()
        try:
            kwargs = {"headers": headers, "timeout": budget}
            if not is_read:
                kwargs["json"] = envelope
            with self._client.stream("GET" if is_read else "POST", endpoint, **kwargs) as response:
                if response.status_code != 200:
                    raise HighFidelityError("MODEL_HTTP_REJECTED", "model returned HTTP " + str(response.status_code))
                if response.headers.get("content-type", "").split(";", 1)[0].strip() != "application/json":
                    raise HighFidelityError("MODEL_PROTOCOL_INVALID", "model response must be JSON")
                chunks = []
                count = 0
                for chunk in response.iter_bytes():
                    count += len(chunk)
                    if count > self.registration.max_response_bytes:
                        raise HighFidelityError("MODEL_RESPONSE_TOO_LARGE", "model response exceeds configured limit")
                    if time.monotonic() - started > budget:
                        raise HighFidelityError("MODEL_TIMEOUT", "model response exceeded its time budget")
                    chunks.append(chunk)
                raw = b"".join(chunks)
            if time.monotonic() - started > budget:
                raise HighFidelityError("MODEL_TIMEOUT", "model response exceeded its time budget")
            try:
                body = json.loads(raw, parse_constant=_reject_constant,
                                  object_pairs_hook=_strict_object)
                _finite_json(body)
                if not isinstance(body, dict):
                    raise ValueError("object required")
            except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
                raise HighFidelityError("MODEL_PROTOCOL_INVALID", "model returned invalid JSON") from exc
            self._check_identity(body, request_id)
            return body
        except httpx.TimeoutException as exc:
            raise HighFidelityError("MODEL_TIMEOUT", "model transport timed out") from exc
        except httpx.HTTPError as exc:
            raise HighFidelityError("MODEL_TRANSPORT_FAILED", "model transport failed") from exc

    @staticmethod
    def _ports_contract(ports: Mapping[str, PortSpec]) -> Dict[str, Any]:
        return {name: {"unit": spec.unit, "shape": list(spec.shape)}
                for name, spec in ports.items()}

    def capabilities(self) -> Dict[str, Any]:
        return self._load_capabilities()

    def _load_capabilities(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        if self._capabilities is not None:
            return dict(self._capabilities)
        body = self._request("capabilities", timeout=timeout)
        cfg = self.registration
        if body.get("state_mode") != cfg.state_mode:
            raise HighFidelityError("MODEL_CAPABILITY_MISMATCH", "registered state mode differs")
        for label in ("inputs", "outputs"):
            if body.get(label) != self._ports_contract(getattr(cfg, label)):
                raise HighFidelityError("MODEL_CAPABILITY_MISMATCH", "registered " + label + " differ")
        operations = body.get("operations")
        required = {"evaluate"}
        if cfg.state_mode == "checkpoint_restore":
            required.update({"checkpoint", "restore", "commit"})
            if body.get("restore_semantics") != "quiescent_checkpoint":
                raise HighFidelityError("MODEL_CAPABILITY_MISMATCH", "quiescent restoration is required")
        if (not isinstance(operations, list) or not all(isinstance(x, str) for x in operations)
                or not required.issubset(set(operations))):
            raise HighFidelityError("MODEL_CAPABILITY_MISMATCH", "required model operations unavailable")
        quiesce_supported = ("quiesce" in operations
                             and body.get("quiesce_semantics") == "cancel_and_fence")
        self._capabilities = {"state_mode": cfg.state_mode, "protocol": PROTOCOL_VERSION,
                              "source_kind": cfg.source_kind, "protocol_verified": True,
                              "quiesce_supported": quiesce_supported}
        return dict(self._capabilities)

    def preflight(self) -> Dict[str, Any]:
        """Check the live bridge and fixed identities; never certify engineering."""
        health = self._request("health")
        if health.get("status") != "ready":
            raise HighFidelityError("MODEL_NOT_READY", "registered model is not ready")
        self.capabilities()
        return {"schema_version": PROTOCOL_VERSION, "status": "protocol_verified",
                "model_id": self.registration.model_id,
                "model_version": self.registration.model_version,
                "case_sha256": self.registration.case_sha256,
                "mesh_sha256": self.registration.mesh_sha256,
                "source_kind": self.registration.source_kind,
                "real_solver_declared": self.registration.source_kind == "real_solver",
                "actual_evaluation_observed": self._observed_evaluations > 0,
                "engineering_validated": False,
                "remaining_evidence": ["independent physical accuracy and validity envelope",
                                       "coupled conservation and final performance acceptance"]}

    def checkpoint(self) -> Dict[str, Any]:
        self.capabilities()
        if self._state_unknown:
            raise HighFidelityError("MODEL_STATE_UNKNOWN", "restore original checkpoint before reuse",
                                   state_unknown=True)
        local = {"session_id": self._session_id, "identity": dict(self._identity),
                 "state_mode": self.registration.state_mode}
        if self.registration.state_mode == "stateless":
            return local
        body = self._request("checkpoint")
        checkpoint_id = body.get("checkpoint_id")
        digest = body.get("state_sha256")
        if (not isinstance(checkpoint_id, str) or not checkpoint_id or len(checkpoint_id) > 256
                or not isinstance(digest, str) or not _SHA256.fullmatch(digest)
                or body.get("quiescent") is not True):
            raise HighFidelityError("MODEL_CHECKPOINT_INVALID", "checkpoint is not a verified quiescent snapshot")
        local.update({"checkpoint_id": checkpoint_id, "state_sha256": digest})
        return local

    def _validated_values(self, values: Mapping[str, Any], specs: Mapping[str, PortSpec],
                          label: str) -> Dict[str, Any]:
        if not isinstance(values, dict) or set(values) != set(specs):
            raise HighFidelityError("MODEL_PORT_INVALID", label + " port names differ")
        result = {}
        for name, spec in specs.items():
            try:
                array = np.asarray(values[name])
                if array.dtype.kind not in "fiu" or array.shape != tuple(spec.shape):
                    raise ValueError("shape or numeric type")
                array = array.astype(np.float64)
                if not np.all(np.isfinite(array)):
                    raise ValueError("non-finite")
            except (ValueError, TypeError, OverflowError) as exc:
                raise HighFidelityError("MODEL_PORT_INVALID", label + " invalid at " + name) from exc
            result[name] = array.tolist()
        return result

    def evaluate(self, inputs: Dict[str, Any], *, evaluation_id: str,
                 timeout_seconds: float) -> Evaluation:
        if (not isinstance(evaluation_id, str) or not evaluation_id or len(evaluation_id) > 256
                or evaluation_id in self._used_evaluations):
            raise HighFidelityError("MODEL_EVALUATION_ID_INVALID", "evaluation identity missing or already used")
        if self._state_unknown:
            raise HighFidelityError("MODEL_STATE_UNKNOWN", "restore original checkpoint before another trial",
                                   state_unknown=True)
        values = self._validated_values(inputs, self.registration.inputs, "input")
        timeout = self._timeout(timeout_seconds)
        started = time.monotonic()
        self._load_capabilities(timeout=timeout)
        timeout -= time.monotonic() - started
        if timeout <= 0.0:
            raise HighFidelityError("MODEL_DEADLINE_EXCEEDED", "model call has no remaining time")
        input_units = {name: spec.unit for name, spec in self.registration.inputs.items()}
        input_sha = _canonical_sha({"inputs": values, "input_units": input_units,
                                   "identity": self._identity})
        issued_at = datetime.now(timezone.utc)
        payload = {"evaluation_id": evaluation_id, "inputs": values,
                   "input_units": input_units, "input_sha256": input_sha,
                   "issued_at": issued_at.isoformat(), "timeout_seconds": timeout}
        self._used_evaluations.add(evaluation_id)
        try:
            body = self._request("evaluate", payload, timeout=timeout)
            if body.get("evaluation_id") != evaluation_id or body.get("input_sha256") != input_sha:
                raise HighFidelityError("MODEL_RESPONSE_IDENTITY_MISMATCH", "evaluation or input content identity differs")
            if type(body.get("solver_exit_code")) is not int or body["solver_exit_code"] != 0:
                raise HighFidelityError("MODEL_SOLVER_FAILED", "external solver exited unsuccessfully")
            if type(body.get("converged")) is not bool:
                raise HighFidelityError("MODEL_PROTOCOL_INVALID", "internal convergence must be explicit")
            residuals = body.get("internal_residuals")
            if (not isinstance(residuals, dict) or not residuals
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0
                           or not math.isfinite(float(v)) for v in residuals.values())):
                raise HighFidelityError("MODEL_PROTOCOL_INVALID", "internal solver residuals are required")
            try:
                completed = datetime.fromisoformat(body["completed_at"].replace("Z", "+00:00"))
                if completed.tzinfo is None:
                    raise ValueError("timezone required")
                skew = self.registration.max_clock_skew_seconds
                if ((issued_at - completed).total_seconds() > skew
                        or (completed - datetime.now(timezone.utc)).total_seconds() > skew):
                    raise ValueError("stale completion time")
            except (KeyError, TypeError, AttributeError, ValueError) as exc:
                raise HighFidelityError("MODEL_RESPONSE_STALE", "invalid or stale completion timestamp") from exc
            output_units = body.get("output_units")
            expected_units = {name: spec.unit for name, spec in self.registration.outputs.items()}
            if output_units != expected_units:
                raise HighFidelityError("MODEL_PORT_INVALID", "output units differ")
            outputs = self._validated_values(body.get("outputs"), self.registration.outputs, "output")
            diagnostics = body.get("diagnostics", {})
            if not isinstance(diagnostics, dict):
                raise HighFidelityError("MODEL_PROTOCOL_INVALID", "diagnostics must be an object")
            diagnostics = dict(diagnostics)
            diagnostics["internal_residuals"] = residuals
            diagnostics["transport_wall_seconds"] = time.monotonic() - started
            diagnostics["solver_exit_code"] = 0
            if body["converged"]:
                self._ready_evaluations.add(evaluation_id)
            self._observed_evaluations += 1
            return Evaluation(outputs=outputs, converged=body["converged"],
                              output_units=expected_units, diagnostics=diagnostics,
                              provenance=dict(self._identity, protocol=PROTOCOL_VERSION,
                                              evaluation_id=evaluation_id, input_sha256=input_sha,
                                              engineering_validated=False))
        except Exception as exc:
            # Even a stateless solver may still have an expensive task running
            # after a transport failure.  Stateless is not a cancellation proof.
            self._state_unknown = True
            self._uncertain_evaluations.add(evaluation_id)
            if isinstance(exc, HighFidelityError):
                exc.state_unknown = self._state_unknown
            raise

    def restore(self, snapshot: Any) -> None:
        if (not isinstance(snapshot, dict) or snapshot.get("session_id") != self._session_id
                or snapshot.get("identity") != self._identity
                or snapshot.get("state_mode") != self.registration.state_mode):
            raise HighFidelityError("MODEL_CHECKPOINT_INVALID", "checkpoint belongs to another model session",
                                   state_unknown=self._state_unknown)
        if self.registration.state_mode == "stateless":
            if self._state_unknown:
                if not self._capabilities or not self._capabilities.get("quiesce_supported"):
                    raise HighFidelityError(
                        "MODEL_QUIESCENCE_UNPROVEN", "remote trial termination cannot be established",
                        state_unknown=True)
                uncertain = sorted(self._uncertain_evaluations)
                try:
                    body = self._request("quiesce", {"abort_evaluation_ids": uncertain}, recovery=True)
                    if (body.get("quiescent") is not True
                            or body.get("session_id") != self._session_id
                            or body.get("resolved_evaluation_ids") != uncertain):
                        raise HighFidelityError("MODEL_QUIESCENCE_UNPROVEN", "remote trial termination is not proven")
                except Exception as exc:
                    if isinstance(exc, HighFidelityError):
                        exc.state_unknown = True
                    raise
                self._state_unknown = False
                self._uncertain_evaluations.clear()
            self._ready_evaluations.clear()
            return
        checkpoint_id = snapshot.get("checkpoint_id")
        digest = snapshot.get("state_sha256")
        if (not isinstance(checkpoint_id, str) or not checkpoint_id
                or not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
            raise HighFidelityError("MODEL_CHECKPOINT_INVALID", "checkpoint identity is incomplete",
                                   state_unknown=True)
        try:
            body = self._request("restore", {"checkpoint_id": checkpoint_id,
                                             "state_sha256": digest,
                                             "abort_evaluation_ids": sorted(self._uncertain_evaluations)},
                                 recovery=True)
            if (body.get("checkpoint_id") != checkpoint_id or body.get("state_sha256") != digest
                    or body.get("restored") is not True or body.get("quiescent") is not True):
                raise HighFidelityError("MODEL_RESTORE_UNPROVEN", "remote state restoration is not proven")
        except Exception as exc:
            self._state_unknown = True
            if isinstance(exc, HighFidelityError):
                exc.state_unknown = True
            raise
        self._state_unknown = False
        self._ready_evaluations.clear()
        self._uncertain_evaluations.clear()

    def commit(self, evaluation_id: str) -> None:
        if self._state_unknown or evaluation_id not in self._ready_evaluations:
            raise HighFidelityError("MODEL_COMMIT_INVALID", "only a validated converged trial may commit",
                                   state_unknown=self._state_unknown)
        if self.registration.state_mode == "stateless":
            self._ready_evaluations.remove(evaluation_id)
            return
        try:
            body = self._request("commit", {"evaluation_id": evaluation_id})
            if body.get("evaluation_id") != evaluation_id or body.get("committed") is not True:
                raise HighFidelityError("MODEL_COMMIT_UNPROVEN", "model commit acknowledgement differs")
        except Exception as exc:
            self._state_unknown = True
            self._uncertain_evaluations.add(evaluation_id)
            if isinstance(exc, HighFidelityError):
                exc.state_unknown = True
            raise
        self._ready_evaluations.remove(evaluation_id)
