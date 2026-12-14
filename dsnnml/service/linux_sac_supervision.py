"""Linux SAC candidate: private subreaper and durable, invocation-bound stop proof."""
import hashlib
import multiprocessing
import os
import signal
import sys
import time

from dsnnml.service.order_repository import _fingerprint
from dsnnml.service.pod_process_identity import capture_pod_process

CONTRACT = "linux-sac-candidate-tree-v1"


def required(run):
    from dsnnml.service.sac_candidate_order import CONTRACT as candidate

    return sys.platform.startswith("linux") and run.get("internal_execution_contract") == candidate


def applies(request):
    from dsnnml.service.sac_candidate_order import CONTRACT as candidate

    spec = request.envelope.parameters.get("incremental")
    return (sys.platform.startswith("linux") and request.runtime.device == "cpu"
            and isinstance(spec, dict) and spec.get("contract") == candidate)


def _launch(journal, key, entry, worker):
    return _fingerprint(dict(contract=CONTRACT, binding=journal["binding"], nonce=journal["nonce"],
                             owner=journal["owner"], request_id=key, request_sha256=entry["request_sha256"],
                             guardian=entry["process"], worker=worker))


def verify(journal, key, entry, status):
    tree = entry.get("sac_tree")
    if type(tree) is not dict or set(tree) != {"contract", "worker", "launch_sha256", "receipt", "sha256"}:
        raise ValueError("SAC tree stop evidence missing")
    worker = tree["worker"]
    receipt = tree["receipt"]
    if (tree["contract"] != CONTRACT or tree["launch_sha256"] != _launch(journal, key, entry, worker)
            or type(receipt) is not dict or set(receipt) != {"active", "reaped", "worker_exitcode", "reason"}
            or type(receipt["active"]) is not int or receipt["active"] != 0
            or type(receipt["reaped"]) is not int or not 1 <= receipt["reaped"] <= 4096
            or type(receipt["worker_exitcode"]) is not int
            or receipt["reason"] not in ("completed", "owner_lost", "terminated")
            or tree["sha256"] != _fingerprint(dict(launch=tree["launch_sha256"], receipt=receipt))
            or status(worker) != "stopped"
            or worker["identity"]["scope"] != journal["owner"]["identity"]["scope"]
            or worker in (journal["owner"], entry["process"])):
        raise ValueError("SAC tree exit or identity not proven")


def guardian(registry, request_json, cancel_event, start_event, response_path, owner_pid, containment):
    """Only this private process adopts or reaps descendants, including new sessions."""
    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service._linux_preview_guardian import _arm, _stop_owned_children
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.node_worker import _node_worker_entry
    from dsnnml.service.process_tree import isolate_current_process_group

    isolate_current_process_group()
    _arm()
    halted = []
    signal.signal(signal.SIGTERM, lambda *_: halted.append(True))
    signal.signal(signal.SIGINT, lambda *_: halted.append(True))
    while not start_event.wait(.02):
        if halted or os.getppid() != owner_pid:
            return
    request = NodeExecutionRequest.from_json(request_json)
    if not containment or not applies(request) or os.getppid() != owner_pid or halted:
        raise ValueError("SAC launch not owned")
    token = request.runtime.metadata["ordinary_launch_token"]
    key = request.request_id
    context = multiprocessing.get_context("spawn")
    gate = context.Event()
    child = context.Process(target=_node_worker_entry, name="dsnnml-sac-worker",
                            args=(registry, request_json, cancel_event, gate, response_path, os.getpid(), True))
    reaped = {}
    try:
        child.start()
        worker = capture_pod_process(child.pid)
        with authority._change(token, "sac_guardian") as (journal, _):
            entry = journal["processes"][key]
            if ("sac_tree" in entry or journal["owner"] != capture_pod_process(owner_pid)
                    or entry["request_sha256"] != hashlib.sha256(request_json.encode()).hexdigest()):
                raise ValueError("SAC launch differs from enrolled request")
            launch = _launch(journal, key, entry, worker)
            entry["sac_tree"] = dict(contract=CONTRACT, worker=worker, launch_sha256=launch)
        if not halted and os.getppid() == owner_pid:
            gate.set()
        reason = "completed"
        while child.is_alive():
            if halted or os.getppid() != owner_pid:
                reason = "terminated" if halted else "owner_lost"
                break
            time.sleep(.01)
        if child.exitcode is not None:
            reaped[child.pid] = child.exitcode
    finally:
        if child.pid is not None:
            _stop_owned_children(reaped)  # Returns only after waitpid reports ECHILD.
            exitcode = reaped[child.pid]
            child._popen.returncode = exitcode  # waitpid already consumed the direct exit.
            child.close()
    receipt = dict(active=0, reaped=len(reaped), worker_exitcode=exitcode, reason=reason)
    with authority._change(token, "sac_guardian") as (journal, _):
        entry = journal["processes"][key]
        if (entry["sac_tree"] != dict(contract=CONTRACT, worker=worker, launch_sha256=launch)
                or launch != _launch(journal, key, entry, worker)):
            raise ValueError("SAC supervisor binding changed")
        entry["sac_tree"].update(receipt=receipt, sha256=_fingerprint(dict(launch=launch, receipt=receipt)))
    if exitcode or reason != "completed":
        raise SystemExit(1)
