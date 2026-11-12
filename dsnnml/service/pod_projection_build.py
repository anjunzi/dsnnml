"""Build a projection from separately pinned continuous operators and fixed POD.

No fitting, dynamics identification, source writes or registration. Execute in
the bounded projection worker when exposing this to external callers.
"""

import hashlib

import torch

from dsnnml.models.reduction import PODReducer, PODReducerConfig, StateSpaceModel
from dsnnml.models.reduction.pod_projection_artifact import _metadata, build_pod_projection_artifact
from dsnnml.service.pod_projection_execution import _contract_npz, _read, _reference


def load_projection_inputs(source, basis):
    """Read pinned operators/basis and shared dimensions, without projection.

    Does not certify orthogonality, physical semantics or a future bundle hash.
    The original builder still performs all numerical/metadata validation.
    """
    source_ref = _reference(source, "dataset", "npz")
    basis_ref = _reference(basis, "dataset", "npz")
    source_meta, basis_meta = source_ref.metadata.copy(), basis_ref.metadata.copy()
    if (source_meta.pop("contract_id", None) != "pod-continuous-source-v1"
            or basis_meta.pop("contract_id", None) != "pod-fixed-basis-v1"):
        raise ValueError("构建须提供连续源算子合同和固定POD基底合同。")
    if (set(source_meta) != {"coordinate_frame", "states", "controls", "outputs"}
            or set(basis_meta) != {"coordinate_frame", "states"}):
        raise ValueError("源与基底物理声明缺失或包含额外字段。")
    source_meta["version"], basis_meta["version"] = source_ref.version, basis_ref.version
    source_bytes = _read(source_ref, 64 * 1024 * 1024)
    basis_bytes = _read(basis_ref, 8 * 1024 * 1024)
    matrices = _contract_npz(source_bytes, "pod-continuous-source-v1")
    fixed = _contract_npz(basis_bytes, "pod-fixed-basis-v1")
    n, r = fixed["basis"].shape
    if (not 1 <= r <= min(n, 256) or fixed["mean"].shape != (n,)
            or matrices["A"].shape != (n, n) or matrices["B"].shape[0] != n
            or matrices["C"].shape[1] != n or not 1 <= matrices["B"].shape[1] <= 128
            or not 1 <= matrices["C"].shape[0] <= 512
            or matrices["D"].shape != (matrices["C"].shape[0], matrices["B"].shape[1])):
        raise ValueError("源算子与固定基底维度不匹配或超过投影预算。")
    # The same declaration checks still run when constructing the numerical
    # bundle. Expose them before construction for read-only order inspection.
    _metadata(source_meta, basis_meta, n, matrices["B"].shape[1], matrices["C"].shape[0])
    return dict(source_ref=source_ref, basis_ref=basis_ref, source_meta=source_meta,
                basis_meta=basis_meta, matrices=matrices, fixed=fixed)


def build_pod_projection(source, basis, *, sample_period_seconds):
    loaded = load_projection_inputs(source, basis)
    return _build_loaded_projection(loaded, sample_period_seconds=sample_period_seconds)


def _build_loaded_projection(loaded, *, sample_period_seconds):
    """Build only from owned snapshots returned by the original bounded reader."""
    matrices, fixed = loaded["matrices"], loaded["fixed"]
    source_ref, basis_ref = loaded["source_ref"], loaded["basis_ref"]
    source_meta, basis_meta = loaded["source_meta"], loaded["basis_meta"]
    n, r = fixed["basis"].shape
    system = StateSpaceModel(*(matrices[name] for name in ("A", "B", "C", "D")))
    pod = PODReducer(PODReducerConfig(n, r)).double()
    pod.basis = torch.from_numpy(fixed["basis"])
    pod.field_mean = torch.from_numpy(fixed["mean"])
    raw = build_pod_projection_artifact(system, pod, sample_period_seconds=sample_period_seconds,
                                        source_metadata=source_meta, basis_metadata=basis_meta)
    provenance = {name: {key: getattr(ref, key) for key in ("artifact_id", "version", "checksum")}
                  for name, ref in (("source", source_ref), ("basis", basis_ref))}
    return raw, {"contract": "pod-projection-build-v1", **provenance,
                 "artifact_sha256": hashlib.sha256(raw).hexdigest(),
                 "sample_period_seconds": float(sample_period_seconds),
                 "training_performed": False}
