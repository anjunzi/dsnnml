"""Direct same-grid POD stage import; an observation, never recovery authority."""
import hashlib
import json
import math
import re
from pathlib import Path

from dsnnml._paths import is_relative_to
from dsnnml.domain.temporal_geometry import MAX_TEMPORAL_BYTES
from dsnnml.domain.temporal_graph import SHAPE
from dsnnml.inference.storage_scope import require_independent_path

CONTRACT = "s3-temporal-pod-stage-v1"


def applies(context):
    return (context.component == "PODReducer" and context.runtime is not None
            and context.runtime.metadata.get("execution_shape") == SHAPE
            and context.runtime.metadata.get("s3_strict_resume") is True)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def checked_reference_path(context, ref):
    """The checksum pass opens its own stream, separate from payload loading."""
    if context.runtime.metadata.get("s3_strict_resume") is not True:
        return ref.local_path()
    path = ref.local_uri_path()
    if path is None:
        raise ValueError("strict temporal reference must be materialized locally")
    require_independent_path(path)
    try:
        return ref.local_path()
    finally:
        require_independent_path(path)


def read_temporal_artifact(ref, limit):
    """Keep the POD reader's local-only restrictions and byte/checksum budget."""
    from dsnnml.service.pod_projection_execution import _read

    return _read(ref, limit, read_guard=require_independent_path)


def _bytes(path, limit):
    require_independent_path(path)
    try:
        if path.is_symlink() or path.resolve(strict=True) != path.absolute() or not 0 < path.stat().st_size <= limit:
            raise ValueError("temporal POD file missing, redirected or oversized")
        with path.open("rb") as stream:
            body = stream.read(limit + 1)
    finally:
        require_independent_path(path)
    if not 0 < len(body) <= limit:
        raise ValueError("temporal POD read exceeds budget")
    return body


def stage_files_valid(store, manifest):
    """Bound even a concurrently growing POD file to its declared size plus one."""
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES

    artifacts, integrity = manifest.get("artifacts"), manifest.get("artifact_integrity")
    if (type(artifacts) is not dict or set(artifacts) != {"checkpoint"}
            or type(integrity) is not dict or set(integrity) != {"checkpoint"}
            or type(integrity["checkpoint"]) is not dict):
        return False
    expected = integrity["checkpoint"]
    size = expected.get("size_bytes")
    path = store._local_artifact_path(artifacts["checkpoint"])
    if type(size) is not int or not 0 < size <= MAX_ARTIFACT_BYTES or path is None:
        return False
    require_independent_path(path)
    try:
        if path.is_symlink() or path.stat().st_size != size:
            return False
        digest, count = hashlib.sha256(), 0
        with path.open("rb") as stream:
            while True:
                chunk = stream.read(min(1024 * 1024, size - count + 1))
                if not chunk:
                    break
                count += len(chunk)
                if count > size:
                    return False
                digest.update(chunk)
        return (count == size and digest.hexdigest() == expected.get("sha256")
                and path.resolve() == path.absolute() and path.stat().st_size == size)
    finally:
        require_independent_path(path)


def _projection(context, result):
    import torch

    from dsnnml.service.stage_manifest import StageManifestStore
    from dsnnml.service.temporal_field_execution import _data
    from dsnnml.training.temporal_field_artifact import load_temporal_projection

    if (set(result.artifacts) != {"checkpoint"} or set(result.output_artifacts) != {"coefficients"}
            or not StageManifestStore._lineage_state_is_supported(context, result)):
        raise ValueError("temporal POD stage descriptor differs")
    read_temporal_artifact(context.inputs["snapshots"], MAX_TEMPORAL_BYTES)
    data = _data(context)
    ref = result.output_artifacts["coefficients"]
    path = checked_reference_path(context, ref)
    require_independent_path(path)
    try:
        projection = load_temporal_projection(path, data, sha256=ref.checksum.split(":")[-1],
                                             node_id=context.node_id, execution_fingerprint=context.execution_fingerprint)
    finally:
        require_independent_path(path)
    basis, energy = projection.pod.basis, projection.pod.explained_var
    dimension, rank = basis.shape
    requested_rank = context.parameters.get("n_modes")
    if requested_rank is not None and (type(requested_rank) is not int or rank != requested_rank):
        raise ValueError("temporal POD rank differs from original node parameters")
    train = data.plans["train"]
    rows = train.stop - train.start
    if requested_rank is None:
        threshold = context.parameters.get("energy_threshold", .99)
        if (type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 < threshold <= 1
                or rank < min(rows, dimension) and float(energy.sum()) + 1e-5 < threshold
                or rank > 1 and float(energy[:-1].sum()) > threshold + 1e-5):
            raise ValueError("temporal POD rank differs from original energy threshold")
    if dimension * rank * rank + 2 * rows * dimension * rank > 64_000_000:
        raise ValueError("temporal POD numerical verification exceeds bounded work")
    if (not torch.allclose(basis.T @ basis, torch.eye(rank), atol=1e-4, rtol=1e-4)
            or (energy < 0).any() or energy.sum() > 1.0001
            or (energy[1:] > energy[:-1] + 1e-6).any()
            or abs(float(energy.sum()) - projection.report["energy_captured"]) > 1e-5):
        raise ValueError("temporal POD fitted basis or energy invalid")
    fields = torch.tensor(data.flat_fields[train.start:train.stop], dtype=torch.float32)
    mean = fields.mean(dim=0)
    if not torch.allclose(projection.pod.field_mean, mean, atol=1e-6, rtol=1e-6):
        raise ValueError("temporal POD mean differs from original training split")
    centered, basis64 = (fields - mean).double(), basis.double()
    coefficients = centered @ basis64
    energies = coefficients.square().sum(dim=0)
    total = centered.square().sum()
    if (not torch.allclose(energy.double(), energies / total.clamp(min=1e-12), atol=1e-6, rtol=1e-4)
            or torch.linalg.norm(centered.T @ coefficients - basis64 * energies)
            > 1e-4 * total + 1e-8):
        raise ValueError("temporal POD modes or energies differ from original training split")
    report = projection.report
    if (set(report) != {"field_dim", "n_modes", "n_snapshots", "energy_captured", "compress_ratio", "singular_values"}
            or any(type(report[name]) is not int for name in ("field_dim", "n_modes", "n_snapshots"))
            or any(type(report[name]) not in (int, float) or not math.isfinite(report[name])
                   for name in ("energy_captured", "compress_ratio"))
            or abs(report["compress_ratio"] - rank / dimension) > 1e-8
            or type(report["singular_values"]) is not list or len(report["singular_values"]) != rank
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                   for value in report["singular_values"])
            or not torch.allclose(torch.tensor(report["singular_values"], dtype=torch.float64),
                                  energies.sqrt(), atol=1e-5, rtol=1e-4)):
        raise ValueError("temporal POD fit report differs from original training split")
    if (ref.metadata.get("source_identity") != projection.source_identity
            or ref.metadata.get("basis_identity") != projection.basis_identity
            or _canonical(result.metrics) != _canonical(projection.report)
            or result.outputs.get("basis_identity") != projection.basis_identity):
        raise ValueError("temporal POD source, basis or report differs")
    return {"artifact_id": ref.artifact_id, "version": ref.version, "checksum": ref.checksum,
            "source_identity": projection.source_identity, "basis_identity": projection.basis_identity}


def read_stage_files(context, root, source_id):
    """Read pinned stage bytes/descriptors; this alone is not numerical evidence."""
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.service.stage_manifest import StageManifestStore
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES

    root = Path(root)
    if (not applies(context) or context.envelope is None or str(context.runtime.device) != "cpu"
            or type(source_id) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", source_id) is None
            or root.name != "stages" or root.parent.name != source_id
            or not root.is_dir() or root.resolve() != root.absolute() or root.is_symlink()):
        raise ValueError("temporal POD requires owned direct CPU source")
    store = StageManifestStore(root)
    path = store._path(context)
    before = _bytes(path, 1024 * 1024)
    manifest = json.loads(before)
    expected = {"status": "succeeded", "stage_id": context.stage_id, "node_id": context.node_id,
                "component": context.component, "execution_fingerprint": context.execution_fingerprint,
                "cache_reusable": True, "inputs": store._inputs(context),
                "execution_envelope": context.envelope.to_dict()}
    if (type(manifest) is not dict
            or any(_canonical(manifest.get(name)) != _canonical(value) for name, value in expected.items())
            or type(manifest.get("execution_runtime")) is not dict
            or manifest["execution_runtime"].get("run_id") != source_id
            or manifest["execution_runtime"].get("device") != "cpu"
            or any(type(manifest.get(name)) is not dict for name in ("metrics", "outputs", "output_artifacts"))):
        raise ValueError("temporal POD direct stage identity differs")
    artifacts = manifest.get("artifacts")
    if type(artifacts) is not dict or set(artifacts) != {"checkpoint"}:
        raise ValueError("temporal POD direct artifacts differ")
    raw = Path(artifacts["checkpoint"])
    owned = store._local_artifact_path(raw)
    if owned is None or raw != owned or raw.is_symlink() or not 0 < owned.stat().st_size <= MAX_ARTIFACT_BYTES:
        raise ValueError("temporal POD checkpoint is external or oversized")
    if not stage_files_valid(store, manifest):
        raise ValueError("temporal POD direct stage integrity differs")
    # Reuse the bounded snapshot; the ordinary reader would reopen as text
    # without this strict branch's size limit and mix two observations.
    result = NodeExecutionResult(metrics=dict(manifest["metrics"]), artifacts=dict(artifacts),
        output_artifacts=store._output_artifacts_from_manifest(manifest["output_artifacts"]),
        outputs=dict(manifest["outputs"]))
    result.restored_manifest = manifest
    if (set(result.output_artifacts) != {"coefficients"}
            or not StageManifestStore._lineage_state_is_supported(context, result)):
        raise ValueError("temporal POD stage descriptor differs")
    ref = result.output_artifacts["coefficients"]
    projection = {"artifact_id": ref.artifact_id, "version": ref.version, "checksum": ref.checksum,
                  "source_identity": ref.metadata.get("source_identity"), "basis_identity": ref.metadata.get("basis_identity")}
    if any(type(projection[key]) is not str or re.fullmatch(r"[0-9a-f]{64}", projection[key]) is None
           for key in ("source_identity", "basis_identity")):
        raise ValueError("temporal POD stage source identity invalid")
    origin = manifest.get("cache_origin")
    if origin is None:
        if projection["artifact_id"] != f"{source_id}:{context.node_id}:coefficients":
            raise ValueError("temporal POD root projection identity differs")
    else:
        previous = origin.get("temporal_pod_stage")
        if (type(previous) is not dict or set(previous) != {"contract", "source_job_id", "manifest_sha256", "projection"}
                or previous.get("contract") != CONTRACT
                or type(previous.get("manifest_sha256")) is not str
                or re.fullmatch(r"[0-9a-f]{64}", previous["manifest_sha256"]) is None
                or type(previous.get("source_job_id")) is not str
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", previous["source_job_id"]) is None
                or previous["source_job_id"] == source_id
                or previous.get("source_job_id") != origin.get("source_job_id")
                or _canonical(previous.get("projection")) != _canonical(projection)
                or origin.get("type") != "source_job"
                or origin.get("source_execution_fingerprint") != context.execution_fingerprint):
            raise ValueError("temporal POD imported direct observation missing or inconsistent")
    if _bytes(path, 1024 * 1024) != before or not stage_files_valid(store, manifest):
        raise ValueError("temporal POD source changed during inspection")
    return {"contract": CONTRACT, "source_job_id": source_id, "manifest_sha256": hashlib.sha256(before).hexdigest(),
            "projection": projection}, store, result


def inspect_stage(context, root, source_id):
    claim, store, result = read_stage_files(context, root, source_id)
    if (_canonical(_projection(context, result)) != _canonical(claim["projection"])
            or hashlib.sha256(_bytes(store._path(context), 1024 * 1024)).hexdigest() != claim["manifest_sha256"]
            or not stage_files_valid(store, result.restored_manifest)):
        raise ValueError("temporal POD source changed during numerical inspection")
    return claim, store, result


def verify_imported(context, result):
    path = Path(result.artifacts["checkpoint"])
    workspace = context.runtime.local_workspace()
    if path.resolve() != path or not is_relative_to(path, workspace):
        raise ValueError("temporal POD imported checkpoint is not owned")
    return _projection(context, result)


def restore_stage(target, context):
    source_id = context.runtime.metadata.get("resume_source_run_id")
    ready_claim = None
    trained_claim, trained_check, trained_source = None, None, None
    if "s3_temporal_checkpoint_claim" in context.runtime.metadata:
        from dsnnml.service.temporal_trained_import import prepare_source

        trained_source, trained_claim, trained_check = prepare_source(context, before_launch=True)
    if "s3_temporal_pretraining_claim" in context.runtime.metadata:
        from dsnnml.service.temporal_import_observation import completed_basis
        from dsnnml.service.temporal_pretraining_execution import require_pretraining

        if not source_id:
            raise ValueError("temporal unstarted phase requires an explicit failed source")
        expected = context.runtime.sibling_workspace(source_id) / "stages"
        if target._restore_sources and target._restore_sources != [(source_id, expected)]:
            raise ValueError("temporal unstarted phase cannot borrow another restore source")
        require_pretraining(context, clean_pod=True, before_launch=True)
        phase = context.runtime.metadata["s3_temporal_pretraining_claim"]
        ready_claim = completed_basis(phase)
        if ready_claim is None:
            return None  # Proven failed POD, not fallback from a missing completed basis.
    if not source_id:
        # Explicit fresh never borrows a global or unrelated fitted basis.
        return None
    expected = context.runtime.sibling_workspace(source_id) / "stages"
    if len(target._restore_sources) != 1 or target._restore_sources[0] != (source_id, expected):
        raise ValueError("temporal POD requires exactly one direct source")
    # The ready phase was numerically checked by the isolated admission reader.
    # Read the same pinned bytes here; the original importer also verifies the
    # copied projection before publishing it, without fitting a new POD.
    reader = read_stage_files if ready_claim is not None or trained_claim is not None else inspect_stage
    # Keep the logical retry parent fixed above. Only the service-admitted
    # complete ancestry can identify another physical, committed basis; a
    # failed import's temporary manifest is never promoted into a source.
    physical_source = ready_claim["source_job_id"] if ready_claim is not None else (trained_source or source_id)
    source_root = context.runtime.sibling_workspace(physical_source) / "stages"
    claim, source, result = reader(context, source_root, physical_source)
    if ready_claim is not None and _canonical(claim) != _canonical(ready_claim):
        raise ValueError("completed unstarted POD differs from admitted basis")
    if trained_claim is not None and _canonical(claim) != _canonical(trained_claim):
        raise ValueError("trained import POD differs from admitted physical ancestor")

    def unchanged():
        if (hashlib.sha256(_bytes(source._path(context), 1024 * 1024)).hexdigest() != claim["manifest_sha256"]
                or not stage_files_valid(source, result.restored_manifest)):
            raise ValueError("temporal POD source changed while importing")
        read_temporal_artifact(context.inputs["snapshots"], MAX_TEMPORAL_BYTES)
        if ready_claim is not None:
            require_pretraining(context, before_launch=True)
        if trained_check is not None:
            trained_check()

    # Saved only in the new stage, not used as a stopped-process/Run grant.
    if ready_claim is not None or trained_claim is not None:
        from dsnnml.service.ordinary_process_authority import temporal_import

        with temporal_import(context.runtime.metadata["ordinary_launch_token"]):
            return target._import_lineage_result(context, physical_source, source, result,
                validation_reason="s3_temporal_direct_pod_no_refit", precommit_check=unchanged,
                temporal_pod_observation=claim)
    return target._import_lineage_result(context, source_id, source, result,
        validation_reason="s3_temporal_direct_pod_no_refit", precommit_check=unchanged,
        temporal_pod_observation=claim)
