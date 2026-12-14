"""Independent process executor for serialized graph-node requests."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import multiprocessing
import os
import tempfile
import time
import typing as _typing
from pathlib import Path
from typing import Any

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionError,
    NodeExecutionObserver,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
)
from dsnnml.service.process_tree import (
    arm_parent_death_containment,
    close_windows_job,
    create_windows_job,
    isolate_current_process_group,
    observe_owned_windows_job_exit,
    terminate_process_tree,
)


class NodeWorkerError(RuntimeError):
    """The node worker process did not return a valid successful response."""


class NodeWorkerTimeoutError(NodeWorkerError):
    """The node worker exceeded its configured wall-clock timeout."""


MAX_RESPONSE_BYTES = 16 * 1024 * 1024


def _check_remaining_budget(callback):
    """Read trusted parent-local authority; never serialize it into the request."""
    if callback is None:
        return
    remaining = callback()
    if type(remaining) not in (int, float) or not math.isfinite(remaining):
        raise NodeWorkerError("node budget returned an invalid remaining duration")
    if remaining <= 0:
        raise NodeWorkerTimeoutError("node cumulative budget exhausted")
    return remaining


class _WorkerBudgetDeadline:
    """Ephemeral Windows spawn bootstrap, never a persistent/restartable lease."""

    def __init__(self, bootstrap, request_json, expected_parent_pid):
        if (type(bootstrap) is not dict or bootstrap.keys() != {"deadline_ns", "request_sha256"}
                or type(bootstrap["deadline_ns"]) is not int or bootstrap["deadline_ns"] <= 0
                or bootstrap["request_sha256"] != hashlib.sha256(request_json.encode("utf-8")).hexdigest()):
            raise NodeWorkerError("invalid worker budget bootstrap")
        self._deadline_ns = bootstrap["deadline_ns"]
        self._parent_pid = expected_parent_pid
        self._pid = os.getpid()
        self._last_ns = time.monotonic_ns()

    def __call__(self):
        if os.getpid() != self._pid or os.getppid() != self._parent_pid:
            raise NodeWorkerError("worker budget owner changed")
        now = time.monotonic_ns()
        if type(now) is not int or now < self._last_ns:
            raise NodeWorkerError("invalid worker budget clock")
        self._last_ns = now
        return max(0, self._deadline_ns - now) / 1000000000.

    def __reduce_ex__(self, protocol):
        raise TypeError("worker budget callback cannot be copied to another owner")


def _write_response(path: str, request_id: str, status: str, **values: Any) -> None:
    raw = _worker_response(request_id, status, **values).encode("utf-8")
    if len(raw) > MAX_RESPONSE_BYTES:
        raise NodeWorkerError("node worker response exceeds 16 MiB; store large data as artifacts")
    Path(path).write_bytes(raw)


def _worker_response(request_id: str, status: str, **values: Any) -> str:
    return json.dumps(
        {
            "schema_version": "1.0",
            "request_id": request_id,
            "status": status,
            **values,
        },
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _node_worker_entry(
    registry: NodeRunnerRegistry,
    request_json: str,
    cancel_event: Any,
    start_event: Any,
    response_path: str,
    expected_parent_pid: int,
    require_parent_death_containment: bool,
    budget_bootstrap=None,
) -> None:
    """Rebuild one JSON request and execute it inside a spawned process."""
    isolate_current_process_group()
    request_id = ""
    try:
        if require_parent_death_containment:
            arm_parent_death_containment(expected_parent_pid)
        start_event.wait()
        request = NodeExecutionRequest.from_json(request_json)
        request_id = request.request_id
        remaining_budget = None
        if budget_bootstrap is not None:
            if os.name != "nt" or not require_parent_death_containment:
                raise NodeWorkerError("worker budget requires Windows parent containment")
            remaining_budget = _WorkerBudgetDeadline(budget_bootstrap, request_json, expected_parent_pid)
            _check_remaining_budget(remaining_budget)
        result = registry.execute_request(
            request,
            cancellation_token=CancellationToken(event=cancel_event),
            remaining_budget=remaining_budget,
        )
        _check_remaining_budget(remaining_budget)
        _write_response(response_path, request_id, "succeeded", result=result.to_transport_dict())
    except CancellationRequested as exc:
        _write_response(response_path, request_id, "canceled", reason=exc.reason, safe_point=exc.safe_point)
    except BaseException as exc:  # noqa: BLE001 - child must report all exits
        _write_response(response_path, request_id, "failed", error=f"{type(exc).__name__}: {exc}")


class NodeProcessExecutor:
    """Supervise one serialized node request in a spawned process."""

    def __init__(
        self,
        *,
        timeout_seconds: _typing.Union[float, None] = None,
        cancel_grace_seconds: float = 30.0,
        start_method: str = "spawn",
        require_parent_death_containment: bool = False,
    ) -> None:
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        if cancel_grace_seconds <= 0:
            raise ValueError("cancel_grace_seconds must be greater than zero")
        if not isinstance(require_parent_death_containment, bool):
            raise TypeError("require_parent_death_containment must be a boolean")
        self.timeout_seconds = timeout_seconds
        self.cancel_grace_seconds = float(cancel_grace_seconds)
        self.require_parent_death_containment = require_parent_death_containment
        self._mp_context = multiprocessing.get_context(start_method)

    @staticmethod
    def _context(
        request: NodeExecutionRequest,
        cancellation_token: _typing.Union[CancellationToken, None],
    ) -> NodeExecutionContext:
        envelope = request.envelope
        return NodeExecutionContext(
            component=envelope.component,
            node_id=envelope.node_id,
            stage_id=envelope.stage_id,
            inputs=dict(envelope.inputs),
            execution_fingerprint=envelope.execution_fingerprint,
            envelope=envelope,
            runtime=request.runtime,
            cancellation_token=cancellation_token,
            request_id=request.request_id,
        )

    @staticmethod
    def _restored(
        context: NodeExecutionContext,
        result: NodeExecutionResult,
    ) -> NodeExecutionResult:
        result.component = context.component
        result.node_id = context.node_id
        result.stage_id = context.stage_id
        result.cache_hit = True
        return result

    def execute(
        self,
        registry: NodeRunnerRegistry,
        request: NodeExecutionRequest,
        *,
        observer: _typing.Union[NodeExecutionObserver, None] = None,
        cancellation_token: _typing.Union[CancellationToken, None] = None,
        before_process_start=None,
        remaining_budget=None,
        on_process_stopped=None,
    ) -> NodeExecutionResult:
        """Optional budget callback runs only in the supervisor, after its start hook.

        The caller owns reservation/qualification/settlement. This callback must
        be bounded and read a fixed deadline, not start a fresh duration per call.
        Restored results consume no new launch. A fixed deadline snapshot travels
        only in private Windows spawn arguments; the authority callback stays here.
        """
        request.validate()
        if remaining_budget is not None and not callable(remaining_budget):
            raise TypeError("remaining_budget must be a trusted callable")
        if on_process_stopped is not None and (not callable(on_process_stopped) or os.name != "nt"):
            raise TypeError("on_process_stopped requires a trusted Windows callback")
        if remaining_budget is not None and (os.name != "nt" or self._mp_context.get_start_method() != "spawn"):
            raise ValueError("node budget transport requires Windows spawn")
        from dsnnml.service import linux_search_supervision
        if linux_search_supervision.applies(request):
            return linux_search_supervision.execute(self, registry, request, observer, cancellation_token)
        context = self._context(request, cancellation_token)
        process = None
        response_directory = None
        start_event = None
        observer_started = False
        windows_job_handle: _typing.Union[int, None] = None
        containment_error = ""
        termination: _typing.Union[_typing.Dict[str, Any], None] = None
        supervision_started = None
        supervise_hpo = False
        supervise_anomaly_hpo = False
        stop_notification_attempted = False
        pod_token = None
        ordinary_token = ordinary_key = None
        pod_gate_release_attempted = False

        def notify_stopped(timed_out):
            nonlocal stop_notification_attempted
            if on_process_stopped is None or stop_notification_attempted:
                return
            stop_notification_attempted = True
            tree = observe_owned_windows_job_exit(process, windows_job_handle, allow_success=True)
            if tree is None:
                raise NodeWorkerError("node owned process-tree exit is unproven")
            on_process_stopped({"tree": tree, "timed_out": timed_out,
                "elapsed_seconds": time.monotonic() - supervision_started})

        try:
            if cancellation_token is not None:
                cancellation_token.raise_if_requested("before_node_worker_start")
            if observer is not None:
                restored = observer.restore(context)
                if restored is not None:
                    restored = self._restored(context, restored)
                    observer.reused(context, restored)
                    return restored
                observer.started(context)
                observer_started = True

            cancel_event = self._mp_context.Event()
            start_event = self._mp_context.Event()
            # A private bounded file has no feeder thread or pipe backpressure.
            # Read only after child exit: partial writes are never accepted as success.
            response_directory = tempfile.TemporaryDirectory(prefix="dsnnml-node-response-")
            response_path = Path(response_directory.name) / "response.json"
            budget_bootstrap = {} if remaining_budget is not None else None
            # These standalone CPU nodes must not keep producing artifacts after
            # their owning service/Run worker dies, even without a budget callback.
            # Serial search was excluded from ordinary launch tokens; it needs
            # this link too, without implying a new stop receipt or retry grant.
            require_containment = (self.require_parent_death_containment or remaining_budget is not None
                                   or on_process_stopped is not None
                                   or request.runtime.metadata.get("onnx_launch_token") is not None
                                   or request.runtime.metadata.get("ordinary_launch_token") is not None
                                   or (request.runtime.device == "cpu"
                                       and request.envelope.component == "CNNFieldEncoder"
                                       and isinstance(request.envelope.parameters.get("hpo"), dict)
                                       and request.envelope.parameters["hpo"].get("workers", 1) == 1)
                                   or request.envelope.component in {"PODProjection", "PODIdentification"})
            request_json = request.to_json()
            target = _node_worker_entry
            if request.envelope.component == "SACAgent" and request.runtime.metadata.get("ordinary_launch_token"):
                from dsnnml.service import linux_sac_supervision

                if linux_sac_supervision.applies(request):
                    target = linux_sac_supervision.guardian
            process = self._mp_context.Process(
                target=target,
                args=(
                    registry,
                    request_json,
                    cancel_event,
                    start_event,
                    str(response_path),
                    os.getpid(),
                    require_containment,
                ) + ((budget_bootstrap,) if budget_bootstrap is not None else ()),
                name=f"dsnnml-node-{request.request_id}",
                daemon=False,
            )
            try:
                supervise_hpo = (
                    request.envelope.component == "CNNFieldEncoder"
                    and isinstance(request.envelope.parameters.get("hpo"), dict)
                    and not (request.runtime.local_workspace() / "hpo").exists()
                )
                supervision_started = time.monotonic()
                supervise_anomaly_hpo = (
                    request.envelope.component == "TransformerAnomalyDetector"
                    and isinstance(request.envelope.parameters.get("hpo"), dict)
                    and not (request.runtime.local_workspace() / "anomaly-search").exists()
                )
                if cancellation_token is not None:
                    cancellation_token.raise_if_requested("before_node_process_start")
                if before_process_start is not None:
                    before_process_start()
                sampled_ns = time.monotonic_ns()
                remaining = _check_remaining_budget(remaining_budget)
                if budget_bootstrap is not None:
                    # Sample BEFORE authority IO: transport must never extend time.
                    budget_bootstrap.update(deadline_ns=sampled_ns + int(remaining * 1000000000),
                        request_sha256=hashlib.sha256(request_json.encode("utf-8")).hexdigest())
                pod_token = request.runtime.metadata.get("pod_launch_token")
                onnx_token = request.runtime.metadata.get("onnx_launch_token")
                ordinary_token = request.runtime.metadata.get("ordinary_launch_token")
                if ordinary_token is not None:
                    from dsnnml.service import ordinary_process_authority as ordinary
                    ordinary_key = ordinary.prepare(ordinary_token, "node", request_json=request_json)
                if onnx_token is not None:
                    from dsnnml.service import onnx_process_authority
                    onnx_process_authority.prepare(onnx_token, "node", request_json=request_json)
                if pod_token is not None:
                    from dsnnml.service import pod_launch_authority
                    pod_launch_authority.prepare(pod_token, "node", request_json=request_json)
                process.start()
                windows_job_handle, containment_error = create_windows_job(process)
                if (
                    require_containment
                    and os.name == "nt"
                    and windows_job_handle is None
                ):
                    termination = terminate_process_tree(
                        process,
                        reason="parent_death_containment_failed",
                        containment_error=containment_error,
                    )
                    raise NodeWorkerError(
                        "node worker could not establish parent-death containment"
                    )
                _check_remaining_budget(remaining_budget)
                if pod_token is not None:
                    pod_launch_authority.bind(pod_token, "node", process.pid)
                if onnx_token is not None:
                    onnx_process_authority.bind(onnx_token, "node", process.pid)
                if ordinary_token is not None:
                    ordinary.bind(ordinary_token, "node", ordinary_key, process.pid)
                pod_gate_release_attempted = True
                start_event.set()
            except Exception:
                # Do not release a waiting child when launch validation failed.
                # The outer exception handler terminates it while still gated.
                raise
            started_at = time.monotonic()
            cancel_started_at: _typing.Union[float, None] = None
            while process.is_alive():
                _check_remaining_budget(remaining_budget)
                now = time.monotonic()
                if cancellation_token is not None and cancellation_token.is_requested:
                    cancel_event.set()
                    if cancel_started_at is None:
                        cancel_started_at = now
                    elif now - cancel_started_at >= self.cancel_grace_seconds:
                        termination = terminate_process_tree(
                            process,
                            reason="cancel_grace_exceeded",
                            windows_job_handle=windows_job_handle,
                            containment_error=containment_error,
                        )
                        error = CancellationRequested(
                            cancellation_token.reason,
                            "node_process_terminated_after_cancel_grace",
                        )
                        error.process_termination = termination
                        if supervise_anomaly_hpo:
                            try:
                                from dsnnml.service.anomaly_search_supervision import (
                                    record_anomaly_cancellation,
                                )
                                tree = observe_owned_windows_job_exit(process, windows_job_handle, allow_success=True)
                                record_anomaly_cancellation(request, time.monotonic() - supervision_started,
                                                            tree_observation=tree, forced=True)
                            except Exception as evidence_error:
                                logging.getLogger(__name__).warning(
                                    "Could not record forced Transformer cancellation for %s: %s",
                                    request.request_id, evidence_error)
                        raise error
                if self.timeout_seconds is not None and now - started_at >= self.timeout_seconds:
                    termination = terminate_process_tree(
                        process,
                        reason="node_timeout",
                        windows_job_handle=windows_job_handle,
                        containment_error=containment_error,
                    )
                    error = NodeWorkerTimeoutError(
                        f"node worker exceeded {self.timeout_seconds:g} seconds"
                    )
                    error.process_termination = termination
                    raise error
                process.join(timeout=0.05)
            process.join(timeout=1.0)
            try:
                if not response_path.is_file():
                    raise FileNotFoundError("node response missing")
                if response_path.stat().st_size > MAX_RESPONSE_BYTES:
                    raise NodeWorkerError("node worker response exceeds 16 MiB")
                with response_path.open("rb") as stream:
                    raw_response = stream.read(MAX_RESPONSE_BYTES + 1)
                if len(raw_response) > MAX_RESPONSE_BYTES:
                    raise NodeWorkerError("node worker response exceeds 16 MiB")
            except FileNotFoundError as exc:
                if supervise_hpo and process.exitcode not in (None, 0):
                    try:
                        from dsnnml.service.cnn_parallel_supervision import record_parallel_failure
                        from dsnnml.service.cnn_search_supervision import record_abnormal_exit

                        tree = observe_owned_windows_job_exit(process, windows_job_handle)
                        elapsed = time.monotonic() - supervision_started
                        parallel_receipt = record_parallel_failure(request, elapsed, tree_observation=tree,
                            exitcode=process.exitcode)
                        if parallel_receipt is None:
                            record_abnormal_exit(request, elapsed, process.exitcode, tree_observation=tree)
                    except Exception as evidence_error:
                        logging.getLogger(__name__).warning(
                            "Could not record supervised HPO exit for %s: %s",
                            request.request_id, evidence_error,
                        )
                raise NodeWorkerError(
                    f"node worker exited without a response (exitcode={process.exitcode})"
                ) from exc
            if process.exitcode != 0:
                raise NodeWorkerError(f"node worker exited abnormally (exitcode={process.exitcode})")
            try:
                response = json.loads(raw_response)
            except (TypeError, ValueError) as exc:
                raise NodeWorkerError("node worker returned invalid JSON") from exc
            if (
                not isinstance(response, dict)
                or response.get("schema_version") != "1.0"
                or response.get("request_id") != request.request_id
            ):
                raise NodeWorkerError("node worker response identity is invalid")
            status = response.get("status")
            if status == "succeeded":
                # Bind the child result before any success/exit evidence is
                # published. Matching the outer request_id alone is insufficient.
                raw_result = response.get("result")
                expected_identity = {
                    "component": request.envelope.component,
                    "node_id": request.envelope.node_id,
                    "stage_id": request.envelope.stage_id,
                }
                if not isinstance(raw_result, dict) or any(
                    raw_result.get(key) != value for key, value in expected_identity.items()
                ):
                    raise NodeWorkerError("node worker result identity does not match request")
            if supervise_anomaly_hpo and status == "canceled":
                try:
                    from dsnnml.service.anomaly_search_supervision import (
                        record_anomaly_cancellation,
                    )
                    tree = observe_owned_windows_job_exit(process, windows_job_handle, allow_success=True)
                    record_anomaly_cancellation(request, time.monotonic() - supervision_started, tree_observation=tree)
                except Exception as evidence_error:
                    logging.getLogger(__name__).warning(
                        "Could not record Transformer cancellation exit for %s: %s", request.request_id, evidence_error)
            if supervise_anomaly_hpo and status in {"failed", "succeeded"}:
                try:
                    from dsnnml.service.anomaly_search_supervision import record_anomaly_exit

                    tree = observe_owned_windows_job_exit(process, windows_job_handle, allow_success=True)
                    if status == "succeeded":
                        NodeExecutionResult.from_transport_dict(response.get("result"))
                    record_anomaly_exit(request, time.monotonic() - supervision_started, tree_observation=tree, outcome=status)
                except Exception as evidence_error:
                    logging.getLogger(__name__).warning(
                        "Could not record Transformer search failure exit for %s: %s", request.request_id, evidence_error,
                    )
            if supervise_hpo and status in {"failed", "canceled", "succeeded"}:
                try:
                    from dsnnml.service.cnn_parallel_supervision import record_parallel_failure

                    tree = observe_owned_windows_job_exit(process, windows_job_handle, allow_success=True)
                    elapsed = time.monotonic() - supervision_started
                    parallel_receipt = (record_parallel_failure(request, elapsed, tree_observation=tree)
                                        if status != "succeeded" else None)
                    if parallel_receipt is None and status in {"failed", "succeeded"}:
                        from dsnnml.service.cnn_search_supervision import record_reported_terminal
                        record_reported_terminal(request, elapsed, raw_response, tree_observation=tree)
                except Exception as evidence_error:
                    logging.getLogger(__name__).warning(
                        "Could not record HPO terminal exit for %s: %s", request.request_id, evidence_error,
                    )
            if status == "succeeded":
                result = NodeExecutionResult.from_transport_dict(response.get("result"))
                _check_remaining_budget(remaining_budget)
                notify_stopped(False)
                if observer is not None:
                    observer.succeeded(context, result)
                return result
            if status == "canceled":
                raise CancellationRequested(
                    cancellation_token.reason if cancellation_token is not None else "",
                    str(response.get("safe_point") or "node_worker"),
                )
            raise NodeWorkerError(str(response.get("error") or "node worker failed"))
        except Exception as exc:
            if process is not None and process.is_alive() and termination is None:
                termination = terminate_process_tree(
                    process,
                    reason="node_worker_exception",
                    windows_job_handle=windows_job_handle,
                    containment_error=containment_error,
                )
                exc.process_termination = termination
            if on_process_stopped is not None and process is not None and process.pid is not None:
                try:
                    notify_stopped(isinstance(exc, NodeWorkerTimeoutError))
                except Exception as evidence_error:
                    # Preserve the execution error, but never invent a receipt or
                    # retry a callback that may already have durably published.
                    exc.exit_evidence_error = evidence_error
                    logging.getLogger(__name__).warning(
                        "Could not record owned node exit for %s: %s", request.request_id, evidence_error)
            if (supervise_anomaly_hpo and process is not None and not isinstance(exc, CancellationRequested)
                    and not (request.runtime.local_workspace() / "anomaly-search/supervised-exit.json").exists()):
                try:
                    from dsnnml.service.anomaly_search_supervision import (
                        record_anomaly_stopped_failure,
                    )
                    tree = observe_owned_windows_job_exit(process, windows_job_handle, allow_success=True)
                    record_anomaly_stopped_failure(request, time.monotonic() - supervision_started,
                                                  tree_observation=tree)
                except Exception as evidence_error:
                    logging.getLogger(__name__).warning(
                        "Could not record Transformer stopped failure for %s: %s", request.request_id, evidence_error)
            if observer is not None and observer_started:
                observer.failed(context, exc)
            if isinstance(exc, CancellationRequested):
                raise
            if isinstance(exc, NodeExecutionError):
                raise
            raise NodeExecutionError(context, exc) from exc
        finally:
            if process is not None and process.is_alive():
                terminate_process_tree(
                    process,
                    reason="node_worker_finalizer",
                    windows_job_handle=windows_job_handle,
                    containment_error=containment_error,
                )
            if pod_token is not None and process is not None and not pod_gate_release_attempted:
                try:
                    pod_launch_authority.abort_before_release(pod_token, "node", process)
                except Exception as evidence_error:
                    logging.getLogger(__name__).warning(
                        "Could not record gated POD abort for %s: %s", request.request_id, evidence_error)
            if windows_job_handle is not None:
                close_windows_job(windows_job_handle)
            if ordinary_token is not None and ordinary_key is not None and process is not None and process.pid is not None:
                try:
                    ordinary.stopped(ordinary_token, "node", ordinary_key, process)
                except Exception as evidence_error:
                    logging.getLogger(__name__).warning("Ordinary node stop remains unverified: %s", evidence_error)
            if response_directory is not None:
                try:
                    response_directory.cleanup()
                except OSError:
                    logging.getLogger(__name__).warning("Could not remove temporary node response directory")
