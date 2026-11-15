"""Private Linux owned-stage executor for TPE development, NOT public admission.

The fresh guardian alone becomes a subreaper. Its receipt describes observed
exit, not a retry permit. Existing TPE routes deliberately remain Windows-only
until lifecycle, authority and historical-reader integration are accepted.
"""
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import time
import uuid

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.cnn_search_exit_evidence import _object, _read
from dsnnml.service.linux_search_supervision import encoded, write_once
from dsnnml.service.node_runner import NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.node_worker import NodeWorkerError, NodeWorkerTimeoutError
from dsnnml.service.pod_process_identity import capture_pod_process, _digest as identity_digest

CONTRACT = "linux-tpe-owned-stage-v1"


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(path, limit=8 * 1024 * 1024):
    return json.loads(_read(path, limit), object_pairs_hook=_object)


def _worker(registry, raw, cancel, start, response, parent, bootstrap):
    # Reuse the request runner and monotonic deadline, not Windows Job evidence.
    from dsnnml.service.node_worker import _WorkerBudgetDeadline, _write_response
    from dsnnml.service.process_tree import arm_parent_death_containment, isolate_current_process_group
    isolate_current_process_group()
    request_id = ""
    try:
        arm_parent_death_containment(parent)
        start.wait()
        request = NodeExecutionRequest.from_json(raw)
        request_id = request.request_id
        budget = _WorkerBudgetDeadline(bootstrap, raw, parent)
        if budget() <= 0:
            raise NodeWorkerTimeoutError("Linux stage budget expired before numerical work")
        result = registry.execute_request(request, cancellation_token=CancellationToken(event=cancel),
                                          remaining_budget=budget)
        if budget() <= 0:
            raise NodeWorkerTimeoutError("Linux stage budget expired before response")
        _write_response(response, request_id, "succeeded", result=result.to_transport_dict())
    except CancellationRequested as exc:
        _write_response(response, request_id, "canceled", reason=exc.reason, safe_point=exc.safe_point)
    except BaseException as exc:
        _write_response(response, request_id, "failed", error="%s: %s" % (type(exc).__name__, exc))


def _guardian(registry, raw, cancel, lifeline, directory, launch, recorder=None):
    from dsnnml.service._linux_preview_guardian import _arm, _stop_owned_children
    from dsnnml.service.process_tree import isolate_current_process_group
    directory = Path(directory)
    isolate_current_process_group()
    _arm()
    if os.getppid() != launch["owner"]["identity"]["pid"] or _json(directory / "launch.json") != launch:
        raise NodeWorkerError("Linux stage owner/launch changed")
    mp = multiprocessing.get_context("spawn")
    start = mp.Event()
    bootstrap = dict(deadline_ns=launch["deadline_ns"], request_sha256=launch["request_sha256"])
    worker = mp.Process(target=_worker, args=(registry, raw, cancel, start,
        str(directory / "response.json"), os.getpid(), bootstrap), daemon=False)
    halted, reaped = [], {}
    signal.signal(signal.SIGTERM, lambda *_: halted.append(True))
    signal.signal(signal.SIGINT, lambda *_: halted.append(True))
    cleaned = False
    try:
        worker.start()
        binding = dict(contract=CONTRACT, launch_sha256=_hash(encoded(launch)),
            guardian=capture_pod_process(os.getpid()), worker=capture_pod_process(worker.pid))
        write_once(directory / "binding.json", encoded(binding))
        reason = "completed"
        # No worker is released before both process identities are durable.
        if lifeline.poll():
            reason = "owner_lost"
        elif time.monotonic_ns() >= launch["deadline_ns"]:
            reason = "deadline"
        else:
            start.set()
            while True:
                if halted:
                    reason = "supervisor_signal"
                    break
                if time.monotonic_ns() >= launch["deadline_ns"]:
                    reason = "deadline"
                    break
                if lifeline.poll(.01):
                    try:
                        message = lifeline.recv_bytes(32)
                    except EOFError:
                        message = b"owner_lost"
                    reason = {b"owner_cancel": "owner_cancel", b"owner_timeout": "deadline",
                              b"owner_lost": "owner_lost"}.get(message)
                    if reason is None:
                        raise NodeWorkerError("invalid Linux stage lifeline message")
                    break
                if os.waitid(os.P_PID, worker.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                    worker.join()
                    reaped[worker.pid] = worker.exitcode
                    break
        _stop_owned_children(reaped)
        cleaned = True
        if worker.pid not in reaped:
            raise NodeWorkerError("Linux stage worker exit unproven")
        worker._popen.returncode = reaped[worker.pid]
        response = directory / "response.json"
        response_hash = _hash(_read(response, 16 * 1024 * 1024)) if response.exists() else None
        receipt = dict(contract=CONTRACT, launch_sha256=_hash(encoded(launch)),
            binding_sha256=_hash(encoded(binding)), response_sha256=response_hash,
            reason=reason, stopped_ns=time.monotonic_ns(), recovery_authorized=False,
            tree=dict(backend="linux_tpe_subreaper", active_processes=0, reaped_processes=len(reaped),
                      supervisor_pid=os.getpid(), child_pid=worker.pid, exitcode=reaped[worker.pid]))
        if recorder is not None:
            try:
                observation = recorder.observe_export_terminal(receipt, launch)
            except Exception:
                # Failure to bind stage files cannot erase actual tree-stop
                # evidence. No formal marker is issued from this fallback.
                write_once(directory / "stopped.json", encoded(receipt))
                raise
            if observation is not None:
                receipt["export_observation"] = observation
        write_once(directory / "stopped.json", encoded(receipt))
        if recorder is not None:
            # The original armed recorder travels only to this guardian, never
            # to the numerical worker or a later service reconstructed from disk.
            recorder.record(receipt, launch)
    finally:
        if worker.pid is not None and not cleaned:
            _stop_owned_children(reaped)
        if worker.pid in reaped:
            worker._popen.returncode = reaped[worker.pid]
            worker.close()
        lifeline.close()


def inspect_stopped(directory, request, launch, guardian_pid):
    """Validate a receipt bound to this live owner's launch; never grant retry."""
    directory = Path(directory)
    paths = ("request.json", "launch.json", "binding.json", "stopped.json")
    original = {name: _read(directory / name, 8 * 1024 * 1024) for name in paths}
    if _read(directory / "request.json", 8 * 1024 * 1024) != request.to_json().encode("utf-8"):
        raise NodeWorkerError("Linux stage request changed")
    if _json(directory / "launch.json") != launch:
        raise NodeWorkerError("Linux stage launch changed")
    binding, stopped = _json(directory / "binding.json"), _json(directory / "stopped.json")
    if (type(binding) is not dict or type(stopped) is not dict
            or set(binding) != {"contract", "launch_sha256", "guardian", "worker"}
            or set(stopped) != ({"contract", "launch_sha256", "binding_sha256", "response_sha256",
                                 "reason", "stopped_ns", "recovery_authorized", "tree"}
                                | ({"export_observation"} if "export_observation" in stopped else set()))):
        raise NodeWorkerError("Linux stage evidence shape invalid")
    for name in ("guardian", "worker"):
        captured = binding[name]
        identity = captured.get("identity") if type(captured) is dict else None
        if (type(captured) is not dict or set(captured) != {"identity", "sha256"}
                or type(identity) is not dict or set(identity) != {"contract", "scope", "pid", "created"}
                or identity["contract"] != "pod-process-identity-v1"
                or identity["scope"] != launch["owner"]["identity"]["scope"]
                or type(identity["pid"]) is not int or not 0 < identity["pid"] <= 0xFFFFFFFF
                or type(identity["created"]) is not int or not 0 < identity["created"] <= 0xFFFFFFFFFFFFFFFF
                or captured["sha256"] != identity_digest(identity)):
            raise NodeWorkerError("Linux stage process binding invalid")
    if (binding.get("contract") != CONTRACT or stopped.get("contract") != CONTRACT
            or binding.get("launch_sha256") != _hash(encoded(launch))
            or stopped.get("launch_sha256") != _hash(encoded(launch))
            or stopped.get("binding_sha256") != _hash(encoded(binding))
            or binding["guardian"]["identity"]["pid"] != guardian_pid
            or stopped.get("recovery_authorized") is not False
            or type(stopped.get("stopped_ns")) is not int or stopped["stopped_ns"] < launch["started_ns"]
            or stopped.get("reason") not in {"completed", "deadline", "owner_cancel", "owner_lost", "supervisor_signal"}):
        raise NodeWorkerError("Linux stage stopped binding invalid")
    tree = stopped.get("tree", {})
    if (type(tree) is not dict
            or set(tree) != {"backend", "active_processes", "reaped_processes", "supervisor_pid", "child_pid", "exitcode"}
            or tree["backend"] != "linux_tpe_subreaper" or type(tree["active_processes"]) is not int
            or tree["active_processes"] != 0 or type(tree["reaped_processes"]) is not int
            or not 1 <= tree["reaped_processes"] <= 4096 or type(tree["exitcode"]) is not int
            or type(tree["supervisor_pid"]) is not int or tree["supervisor_pid"] != guardian_pid
            or type(tree["child_pid"]) is not int or tree["child_pid"] != binding["worker"]["identity"]["pid"]
            or len({tree["child_pid"], guardian_pid, launch["owner"]["identity"]["pid"]}) != 3):
        raise NodeWorkerError("Linux stage tree exit unproven")
    path = directory / "response.json"
    if stopped.get("response_sha256") != (_hash(_read(path, 16 * 1024 * 1024)) if path.exists() else None):
        raise NodeWorkerError("Linux stage response changed")
    if "export_observation" in stopped:
        from dsnnml.service.linux_tpe_binding import validate_export_observation

        if stopped["reason"] != "owner_lost":
            raise NodeWorkerError("export observation requires original owner loss")
        validate_export_observation(request.runtime.local_workspace().absolute(), launch, stopped["export_observation"])
    if any(_read(directory / name, 8 * 1024 * 1024) != raw for name, raw in original.items()):
        raise NodeWorkerError("Linux stage evidence changed during inspection")
    return stopped


def execute(registry, request, *, directory, timeout_seconds, remaining_budget,
            before_process_start, on_process_stopped=None, cancellation_token=None,
            supervision_binding_sha256=None, guardian_recorder=None):
    """Trusted internal seam; all evidence goes into a new owned stage directory.

Only the private armed recorder travels to the guardian; caller callbacks stay
in the caller. A single sampled deadline is transported; neither
spawn nor retries reset it. No integration with public TPE admission yet.
"""
    if not sys.platform.startswith("linux") or request.runtime.device != "cpu":
        raise ValueError("Linux owned stage requires Linux CPU")
    if guardian_recorder is not None:
        from dsnnml.service.linux_tpe_binding import _GuardianRecorder
        if type(guardian_recorder) is not _GuardianRecorder:
            raise ValueError("Linux stage requires its trusted guardian recorder")
    request.validate()
    if supervision_binding_sha256 is not None:
        import re
        if not isinstance(supervision_binding_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", supervision_binding_sha256):
            raise ValueError("invalid Linux supervision binding digest")
    if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0
            or not callable(remaining_budget) or not callable(before_process_start)
            or on_process_stopped is not None and not callable(on_process_stopped)):
        raise ValueError("Linux owned stage requires bounded trusted callbacks")
    root, directory = request.runtime.local_workspace().absolute(), Path(directory).absolute()
    if root.resolve(strict=True) != root or root not in directory.parents or directory.resolve() != directory:
        raise ValueError("Linux stage evidence outside owned workspace")
    for parent in directory.parents:
        if parent.exists() and parent.resolve() != parent:
            raise ValueError("Linux stage redirected parent")
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("before_linux_tpe_stage")
    directory.mkdir(parents=True, exist_ok=False)
    raw = request.to_json()
    started = time.monotonic_ns()
    before_process_start()
    sampled = time.monotonic_ns()
    remaining = remaining_budget()
    if type(remaining) not in (int, float) or not math.isfinite(remaining) or remaining <= 0:
        raise NodeWorkerTimeoutError("Linux stage remaining budget unavailable or exhausted")
    launch = dict(contract=CONTRACT, nonce=uuid.uuid4().hex, request_sha256=_hash(raw.encode("utf-8")),
        owner=capture_pod_process(os.getpid()), started_ns=started,
        deadline_ns=min(started + int(timeout_seconds * 1e9), sampled + int(remaining * 1e9)))
    if supervision_binding_sha256 is not None:
        launch["supervision_binding_sha256"] = supervision_binding_sha256
    write_once(directory / "request.json", raw.encode("utf-8"))
    write_once(directory / "launch.json", encoded(launch))
    mp = multiprocessing.get_context("spawn")
    reader, writer = mp.Pipe(duplex=False)
    cancel = mp.Event()
    process = mp.Process(target=_guardian,
        args=(registry, raw, cancel, reader, str(directory), launch, guardian_recorder), daemon=False)
    try:
        process.start()
        reader.close()
        while process.is_alive():
            if cancellation_token is not None and cancellation_token.is_requested and not writer.closed:
                cancel.set()
                try:
                    writer.send_bytes(b"owner_cancel")
                except BrokenPipeError:
                    # The original guardian can exit between the alive check
                    # and this write. A closed pipe proves nothing: still join
                    # and validate its original stop/formal receipt below.
                    pass
                finally:
                    writer.close()
            if time.monotonic_ns() > launch["deadline_ns"] + 3000000000:
                raise NodeWorkerError("Linux stage guardian stop unproven")
            process.join(.02)
        process.join()
        if process.exitcode != 0:
            raise NodeWorkerError("Linux stage guardian failed; no trusted stopped observation")
        stopped = inspect_stopped(directory, request, launch, process.pid)
        if on_process_stopped is not None:
            on_process_stopped(stopped)
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("linux_tpe_stage_stopped")
        if stopped["reason"] == "deadline":
            raise NodeWorkerTimeoutError("Linux stage cumulative deadline reached")
        if stopped["reason"] != "completed" or stopped["tree"]["exitcode"] != 0:
            raise NodeWorkerError("Linux stage worker exited without successful completion")
        response_raw = _read(directory / "response.json", 16 * 1024 * 1024)
        if _hash(response_raw) != stopped["response_sha256"]:
            raise NodeWorkerError("Linux stage response changed before consumption")
        response = json.loads(response_raw, object_pairs_hook=_object)
        if response.get("schema_version") != "1.0" or response.get("request_id") != request.request_id:
            raise NodeWorkerError("Linux stage response identity differs")
        if response.get("status") == "canceled":
            raise CancellationRequested(response.get("reason", ""), response.get("safe_point", "linux_stage"))
        if response.get("status") != "succeeded":
            raise NodeWorkerError(response.get("error") or "Linux stage failed")
        result = NodeExecutionResult.from_transport_dict(response["result"])
        if any(getattr(result, k) != getattr(request.envelope, k) for k in ("component", "node_id", "stage_id")):
            raise NodeWorkerError("Linux stage result identity differs")
        return result
    finally:
        writer.close()
        reader.close()
        if process.pid is not None:
            process.join(2.5)
            if process.is_alive():
                process.kill()
                process.join(.5)
            if not process.is_alive():
                process.close()
