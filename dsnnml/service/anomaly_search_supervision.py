"""Owned worker exit evidence; not a recovery authorization."""

import hashlib
import json
import os

from dsnnml.service.anomaly_search_evidence import search_identity
from dsnnml.service.anomaly_search_plan import plan_anomaly_search
from dsnnml.service.anomaly_search_preview import _progress
from dsnnml.service.anomaly_search_recovery_plan import _number
from dsnnml.service.cnn_search_exit_evidence import _object, _read
from dsnnml.service.cnn_search_supervision import validate_tree_observation
from dsnnml.service.node_runner import NodeExecutionContext


def _state(request, raw, elapsed, *, phase="failed"):
    envelope = request.envelope
    state = json.loads(raw, object_pairs_hook=_object)
    if (envelope.component != "TransformerAnomalyDetector" or request.runtime.device != "cpu"
            or not _number(elapsed)
            or not isinstance(state, dict) or state.get("schema_version") != "1.1"
            or state.get("phase") != phase or state.get("run_id") != request.runtime.run_id
            or state.get("node_id") != envelope.node_id):
        raise ValueError("Transformer supervised failure identity differs")
    context = NodeExecutionContext(component=envelope.component, node_id=envelope.node_id,
        stage_id=envelope.stage_id, inputs=envelope.inputs, execution_fingerprint=envelope.execution_fingerprint,
        envelope=envelope, runtime=request.runtime, request_id=request.request_id)
    expected = search_identity(context, state.get("dataset_sha256"), plan_anomaly_search(context))
    if state.get("search_identity") != expected:
        raise ValueError("Transformer supervised search identity differs")
    root = request.runtime.local_workspace() / "anomaly-search"
    inherited, recovery_sha = 0., None
    if (root / "recovery.json").exists():
        recovery_raw = _read(root / "recovery.json", 2 * 1024 * 1024)
        receipt = json.loads(recovery_raw, object_pairs_hook=_object)
        if (not isinstance(receipt, dict) or receipt.get("destination_run_id") != request.runtime.run_id
                or receipt.get("status") != "imported_not_executed" or receipt.get("search_identity") != expected):
            raise ValueError("Transformer imported budget receipt differs")
        inherited = receipt.get("charged_elapsed_seconds")
        recovery_sha = hashlib.sha256(recovery_raw).hexdigest()
    observed = state.get("elapsed_seconds")
    if (not _number(inherited) or not _number(observed)
            or not inherited <= observed <= inherited + elapsed):
        raise ValueError("Transformer supervisor does not bound observed time")
    return inherited, recovery_sha


def record_anomaly_failure(request, elapsed_seconds, *, tree_observation):
    return record_anomaly_exit(request, elapsed_seconds, tree_observation=tree_observation, outcome="failed")


def record_anomaly_exit(request, elapsed_seconds, *, tree_observation, outcome):
    """Only call after joined owned worker and validated failed response.

    The supervisor must observe the search directory absent before spawning.
    Hard exits, cancellation and unbounded/unowned process trees are excluded.
    """
    if outcome not in {"failed", "succeeded"}:
        raise ValueError("unsupported Transformer supervised outcome")
    validate_tree_observation(tree_observation, 0, allow_success=True)
    root = request.runtime.local_workspace() / "anomaly-search"
    if not (root / "progress.json").exists():
        return None
    raw = _progress(root / "progress.json")
    inherited, recovery_sha = _state(request, raw, elapsed_seconds, phase="completed" if outcome == "succeeded" else "failed")
    original = request.to_json().encode("utf-8")
    if len(original) > 8 * 1024 * 1024:
        raise ValueError("Transformer supervised request exceeds bounds")
    receipt = dict(schema_version="1.0", kind="transformer_search_reported_" + ("success" if outcome == "succeeded" else "failure") + "_exit",
        request_sha256=hashlib.sha256(original).hexdigest(), journal_sha256=hashlib.sha256(raw).hexdigest(),
        recovery_sha256=recovery_sha, inherited_elapsed_seconds=inherited,
        elapsed_seconds_upper_bound=elapsed_seconds, tree_observation=tree_observation, recovery_authorized=False)
    for name, data in (("supervised-request.json", original),
                       ("supervised-exit.json", json.dumps(receipt, allow_nan=False).encode())):
        with (root / name).open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    return root / "supervised-exit.json"


def inspect_anomaly_failure(request):
    return inspect_anomaly_exit(request, outcome="failed")


def record_anomaly_stopped_failure(request, elapsed_seconds, *, tree_observation):
    """Settlement-only evidence after an owned worker fails or is terminated."""
    exitcode = tree_observation.get("exitcode") if isinstance(tree_observation, dict) else None
    validate_tree_observation(tree_observation, exitcode, allow_success=True)
    if (not _number(elapsed_seconds) or request.envelope.component != "TransformerAnomalyDetector"
            or request.runtime.device != "cpu"):
        raise ValueError("invalid Transformer stopped failure")
    receipt = dict(schema_version="1.0", kind="transformer_stopped_failure_exit",
        request_sha256=hashlib.sha256(request.to_json().encode("utf-8")).hexdigest(),
        elapsed_seconds_upper_bound=elapsed_seconds, tree_observation=tree_observation, recovery_authorized=False)
    with (request.runtime.local_workspace() / "supervised-anomaly-stopped.json").open("xb") as stream:
        stream.write(json.dumps(receipt, allow_nan=False).encode())
        stream.flush()
        os.fsync(stream.fileno())


def inspect_anomaly_stopped_failure(request):
    """Not accepted by inspect_anomaly_failure or source recovery admission."""
    path = request.runtime.local_workspace() / "supervised-anomaly-stopped.json"
    raw = _read(path, 65536)
    value = json.loads(raw, object_pairs_hook=_object)
    if (not isinstance(value, dict) or set(value) != {"schema_version", "kind", "request_sha256",
            "elapsed_seconds_upper_bound", "tree_observation", "recovery_authorized"}
            or value["schema_version"] != "1.0" or value["kind"] != "transformer_stopped_failure_exit"
            or value["recovery_authorized"] is not False or not _number(value["elapsed_seconds_upper_bound"])
            or request.envelope.component != "TransformerAnomalyDetector" or request.runtime.device != "cpu"
            or value["request_sha256"] != hashlib.sha256(request.to_json().encode("utf-8")).hexdigest()):
        raise ValueError("Transformer stopped failure evidence differs")
    tree = value["tree_observation"]
    validate_tree_observation(tree, tree.get("exitcode") if isinstance(tree, dict) else None, allow_success=True)
    if _read(path, 65536) != raw:
        raise ValueError("Transformer stopped failure evidence changed")
    return {**value, "inherited_elapsed_seconds": 0., "receipt_sha256": hashlib.sha256(raw).hexdigest()}


def record_anomaly_cancellation(request, elapsed_seconds, *, tree_observation, forced=False):
    """An owned canceled worker, joined and observed empty; no resume permit.

    Unlike recovery evidence, cancellation settlement does not require a saved
    checkpoint or journal. Cancellation can happen during import/preparation.
    Forced cancellation is a distinct receipt kind and accepts the observed
    exit code only after the supervisor has terminated its owned Job Object.
    """
    if type(forced) is not bool:
        raise ValueError("invalid Transformer cancellation mode")
    exitcode = tree_observation.get("exitcode") if forced and isinstance(tree_observation, dict) else 0
    validate_tree_observation(tree_observation, exitcode, allow_success=True)
    if not _number(elapsed_seconds) or request.envelope.component != "TransformerAnomalyDetector":
        raise ValueError("invalid Transformer cancellation supervision")
    raw = request.to_json().encode("utf-8")
    receipt = dict(schema_version="1.0", kind=("transformer_forced_cancellation_exit" if forced
                                               else "transformer_reported_cancellation_exit"),
        request_sha256=hashlib.sha256(raw).hexdigest(), elapsed_seconds_upper_bound=elapsed_seconds,
        tree_observation=tree_observation, recovery_authorized=False)
    target = request.runtime.local_workspace() / "supervised-anomaly-cancel.json"
    with target.open("xb") as stream:
        stream.write(json.dumps(receipt, allow_nan=False).encode())
        stream.flush()
        os.fsync(stream.fileno())


def inspect_anomaly_cancellation(request):
    path = request.runtime.local_workspace() / "supervised-anomaly-cancel.json"
    raw = _read(path, 65536)
    receipt = json.loads(raw, object_pairs_hook=_object)
    if (not isinstance(receipt, dict) or set(receipt) != {"schema_version", "kind", "request_sha256",
            "elapsed_seconds_upper_bound", "tree_observation", "recovery_authorized"}
            or receipt["schema_version"] != "1.0" or receipt["kind"] not in {
                "transformer_reported_cancellation_exit", "transformer_forced_cancellation_exit"}
            or receipt["recovery_authorized"] is not False
            or request.envelope.component != "TransformerAnomalyDetector"
            or receipt["request_sha256"] != hashlib.sha256(request.to_json().encode("utf-8")).hexdigest()
            or not _number(receipt["elapsed_seconds_upper_bound"])):
        raise ValueError("Transformer cancellation evidence differs")
    tree = receipt["tree_observation"]
    exitcode = tree.get("exitcode") if receipt["kind"] == "transformer_forced_cancellation_exit" and isinstance(tree, dict) else 0
    validate_tree_observation(tree, exitcode, allow_success=True)
    if _read(path, 65536) != raw:
        raise ValueError("Transformer cancellation evidence changed")
    return {**receipt, "inherited_elapsed_seconds": 0., "receipt_sha256": hashlib.sha256(raw).hexdigest()}


def inspect_anomaly_exit(request, *, outcome):
    if outcome not in {"failed", "succeeded"}:
        raise ValueError("unsupported Transformer supervised outcome")
    root = request.runtime.local_workspace() / "anomaly-search"
    def observe():
        return (_read(root / "supervised-request.json", 8 * 1024 * 1024),
                _progress(root / "progress.json"), _read(root / "supervised-exit.json", 65536))
    original, raw, evidence = observe()
    receipt = json.loads(evidence, object_pairs_hook=_object)
    keys = {"schema_version", "kind", "request_sha256", "journal_sha256", "recovery_sha256",
            "inherited_elapsed_seconds", "elapsed_seconds_upper_bound", "tree_observation", "recovery_authorized"}
    if (not isinstance(receipt, dict) or set(receipt) != keys or receipt["schema_version"] != "1.0"
            or receipt["kind"] != "transformer_search_reported_" + ("success" if outcome == "succeeded" else "failure") + "_exit"
            or receipt["recovery_authorized"] is not False
            or original != request.to_json().encode("utf-8")
            or receipt["request_sha256"] != hashlib.sha256(original).hexdigest()
            or receipt["journal_sha256"] != hashlib.sha256(raw).hexdigest()):
        raise ValueError("Transformer supervisor evidence differs")
    validate_tree_observation(receipt["tree_observation"], 0, allow_success=True)
    inherited, sha = _state(request, raw, receipt["elapsed_seconds_upper_bound"],
                            phase="completed" if outcome == "succeeded" else "failed")
    if inherited != receipt["inherited_elapsed_seconds"] or sha != receipt["recovery_sha256"] or observe() != (original, raw, evidence):
        raise ValueError("Transformer supervised source changed")
    return {**receipt, "receipt_sha256": hashlib.sha256(evidence).hexdigest()}


def inspect_anomaly_delivery(request):
    """Read-only successful node delivery evidence, never whole-Run success."""
    from dsnnml.service.stage_manifest import StageManifestStore

    receipt = inspect_anomaly_exit(request, outcome="succeeded")
    envelope = request.envelope
    context = NodeExecutionContext(component=envelope.component, node_id=envelope.node_id,
        stage_id=envelope.stage_id, inputs=envelope.inputs, execution_fingerprint=envelope.execution_fingerprint,
        envelope=envelope, runtime=request.runtime, request_id=request.request_id)
    workspace = request.runtime.local_workspace()
    if not (workspace / "stages").is_dir():
        raise ValueError("Transformer delivery stage missing")
    store = StageManifestStore(workspace / "stages")
    path = store._path(context)
    raw = _read(path, 2 * 1024 * 1024)
    manifest = json.loads(raw, object_pairs_hook=_object)
    expected = {"model": workspace / "onnx/blackbox_step.onnx",
                "checkpoint": workspace / "anomaly/transformer_anomaly.pt",
                "report": workspace / "anomaly/report.json", "base_card": workspace / "anomaly/card.json"}
    if (not isinstance(manifest, dict) or manifest.get("execution_request_id") != request.request_id
            or manifest.get("artifacts") != {key: str(value) for key, value in expected.items()}):
        raise ValueError("Transformer delivery paths or request differ")
    for artifact in expected.values():
        if artifact.resolve(strict=True) != artifact.absolute() or artifact.stat().st_size > 512 * 1024 * 1024:
            raise ValueError("Transformer delivery is redirected or exceeds bounds")
    result, reason = store._restore_from_path(context, path)
    if result is None or not isinstance(result.outputs.get("summary"), dict):
        raise ValueError("Transformer delivery cannot be restored: " + reason)
    if _read(path, 2 * 1024 * 1024) != raw or inspect_anomaly_exit(request, outcome="succeeded") != receipt:
        raise ValueError("Transformer delivery evidence changed")
    return {"receipt": receipt, "stage_sha256": hashlib.sha256(raw).hexdigest(),
            "result": result, "run_success_authorized": False}
