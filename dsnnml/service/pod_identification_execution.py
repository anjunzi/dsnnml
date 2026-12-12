"""Pinned local inputs for sampled POD identification and held-out evaluation.

Internal CPU entry point, not public admission. Provider group/provenance
declarations are checked for consistency, not certified as physical truth.
"""

import hashlib
import json

from dsnnml.models.reduction.pod_identification import _times, identify_pod_dynamics
from dsnnml.models.reduction.pod_projection_artifact import _coordinates, _text
from dsnnml.service.pod_identification_contracts import (
    TOTAL_ELEMENT_LIMIT,
    TOTAL_ESTIMATED_WORK_LIMIT,
    reader_spec,
)
from dsnnml.service.pod_projection_execution import _numeric_npz, _read, _reference


def build_from_artifacts(basis, training, evaluation, *, sample_period_seconds):
    """Build owned package bytes only after source admission and held-out evaluation."""
    from dsnnml.models.reduction.pod_identification_artifact import build_identification_artifact

    model, report = identify_from_artifacts(basis, training, evaluation, sample_period_seconds=sample_period_seconds)
    raw = build_identification_artifact(model, report)
    return raw, {**report, "artifact_sha256": hashlib.sha256(raw).hexdigest()}


def _preflight(arrays, data, period):
    """Check the whole request before fitting; arithmetic estimate, not wall time."""
    import math

    if isinstance(period, bool) or not isinstance(period, (int, float)) or not math.isfinite(period) or period <= 0:
        raise ValueError("辨识采样周期必须是有限正数秒。")
    n, r = arrays["basis"].shape
    if not 1 <= n <= 2048 or not 1 <= r <= min(n, 256) or arrays["mean"].shape != (n,):
        raise ValueError("辨识基底维数不匹配。")
    m, p = data["training"][0]["controls"].shape[1], data["training"][0]["outputs"].shape[1]
    if not 1 <= m <= 128 or not 1 <= p <= 512:
        raise ValueError("辨识控制/输出维数超出预算。")
    estimated = n * r * r
    training_count = 0
    for role in ("training", "evaluation"):
        for trajectory in data[role]:
            count = len(trajectory["controls"])
            if (not 1 <= count <= 10000 or trajectory["states"].shape != (count + 1, n)
                    or trajectory["controls"].shape != (count, m) or trajectory["outputs"].shape != (count, p)):
                raise ValueError("辨识整批轨迹维数/对齐不符合合同。")
            _times(trajectory["times_seconds"], count, period)
            if role == "training":
                training_count += count
                width = r + m + 1
                estimated += (count + 1) * n * r + count * width * (width + r + p)
            else:
                estimated += n * r + (count + 1) * n * r + count * (r * r + r * m + p * (r + m))
                if (count + 1) * (n + r) + count * p > TOTAL_ELEMENT_LIMIT:
                    raise ValueError("辨识验收预测输出超过元素预算。")
    if not r + m + 1 <= training_count <= 10000:
        raise ValueError("辨识训练总转移数不足或超限。")
    if estimated > TOTAL_ESTIMATED_WORK_LIMIT:
        raise ValueError("辨识整批拟合及验收累计运算超过预算。")
    return estimated


def load_identification_inputs(basis, training, evaluation, *, sample_period_seconds):
    """Read bounded pinned inputs and check partitions/geometry, without fitting.

    Numerical basis orthogonality, design rank and conditioning still belong to
    identify_pod_dynamics. This read-only observation is not production approval.
    """
    if any(not isinstance(group, list) or not 1 <= len(group) <= 128 for group in (training, evaluation)):
        raise ValueError("训练与验收各需1至128条独立轨迹引用。")
    fixed = _reference(basis, "dataset", "npz")
    meta = fixed.metadata
    if (set(meta) != {"contract_id", "coordinate_frame", "states", "fit_group_ids"}
            or meta["contract_id"] != "pod-identification-basis-v1"):
        raise ValueError("辨识基底须显式声明固定基底合同与拟合来源组。")
    _text(meta["coordinate_frame"])
    groups = meta["fit_group_ids"]
    if not isinstance(groups, list) or not 1 <= len(groups) <= 128:
        raise ValueError("基底须提供非空拟合来源组，不接受来源未知基底。")
    for group in groups:
        _text(group)
    if len(set(groups)) != len(groups):
        raise ValueError("基底来源组重复。")
    basis_spec = reader_spec("pod-identification-basis-v1")
    arrays = _numeric_npz(_read(fixed, basis_spec["byte_limit"]), **basis_spec)
    _coordinates(meta["states"], arrays["basis"].shape[0])
    refs, data = {}, {}
    seen_ids, seen_bytes, seen_numeric = set(), set(), set()
    total = arrays["basis"].size + arrays["mean"].size
    coordinates = None
    for role, values in (("training", training), ("evaluation", evaluation)):
        refs[role], data[role] = [], []
        for value in values:
            ref = _reference(value, "dataset", "npz")
            declaration = ref.metadata
            expected = {"contract_id", "coordinate_frame", "states", "controls", "outputs", "group_id",
                        "role", "time_unit", "control_hold", "output_alignment"}
            if (set(declaration) != expected or declaration["contract_id"] != "pod-identification-trajectory-v1"
                    or declaration["role"] != role or declaration["time_unit"] != "s"
                    or declaration["control_hold"] != "zero_order" or declaration["output_alignment"] != "interval_start"
                    or declaration["states"] != meta["states"] or declaration["coordinate_frame"] != meta["coordinate_frame"]):
                raise ValueError("辨识轨迹角色、物理坐标或时间声明不匹配。")
            _text(declaration["group_id"])
            if ref.artifact_id in seen_ids or ref.checksum in seen_bytes:
                raise ValueError("训练/验收引用重复，不允许换角色重用同一数据。")
            seen_ids.add(ref.artifact_id)
            seen_bytes.add(ref.checksum)
            trajectory_spec = reader_spec("pod-identification-trajectory-v1")
            loaded = _numeric_npz(_read(ref, trajectory_spec["byte_limit"]), **trajectory_spec)
            total += sum(array.size for array in loaded.values())
            if total > TOTAL_ELEMENT_LIMIT:
                raise ValueError("辨识训练和验收总输入超过元素预算。")
            for name in ("states", "controls", "outputs"):
                _coordinates(declaration[name], loaded[name].shape[1])
            axes = {name: declaration[name] for name in ("states", "controls", "outputs")}
            if coordinates is not None and coordinates != axes:
                raise ValueError("所有轨迹须使用相同有序坐标和单位，不自动重排/换算。")
            coordinates = axes
            digest = hashlib.sha256()
            for name, array in sorted(loaded.items()):
                digest.update(json.dumps([name, list(array.shape)]).encode())
                digest.update(array.astype("<f8").tobytes())
            if digest.hexdigest() in seen_numeric:
                raise ValueError("训练/验收数值轨迹重复，不能通过重新封装获得独立性。")
            seen_numeric.add(digest.hexdigest())
            refs[role].append(ref)
            data[role].append(loaded)
    train_groups = {ref.metadata["group_id"] for ref in refs["training"]}
    test_groups = {ref.metadata["group_id"] for ref in refs["evaluation"]}
    if train_groups & test_groups or not set(groups) <= train_groups:
        raise ValueError("训练/验收来源组必须互斥，基底拟合来源必须仅来自训练组。")
    estimated = _preflight(arrays, data, sample_period_seconds)
    return dict(arrays=arrays, data=data, basis=fixed, references=refs,
                coordinates=coordinates, estimated_work=estimated)


def identify_from_artifacts(basis, training, evaluation, *, sample_period_seconds):
    """Return owned model + JSON report; no registration, source writes or Run."""
    loaded = load_identification_inputs(basis, training, evaluation, sample_period_seconds=sample_period_seconds)
    arrays, data, fixed, refs = loaded["arrays"], loaded["data"], loaded["basis"], loaded["references"]
    coordinates, estimated, meta = loaded["coordinates"], loaded["estimated_work"], fixed.metadata
    model, fit_report = identify_pod_dynamics(arrays["basis"], arrays["mean"], data["training"],
                                             sample_period_seconds=sample_period_seconds)
    reports = [model.evaluate_trajectory(item["states"][0], item["controls"], times_seconds=item["times_seconds"],
        reference_states=item["states"], reference_outputs=item["outputs"]) for item in data["evaluation"]]

    def identity(ref):
        return {key: getattr(ref, key) for key in ("artifact_id", "version", "checksum", "metadata")}

    return model, {"contract": "pod-identification-execution-v1", "basis": identity(fixed),
        "training": [identity(ref) for ref in refs["training"]],
        "evaluation": [{"source": identity(ref), "metrics": report} for ref, report in zip(refs["evaluation"], reports)],
        "fit": fit_report, "coordinates": coordinates, "coordinate_frame": meta["coordinate_frame"],
        "estimated_work": estimated,
        "split_status": "declared_groups_disjoint_and_no_duplicate_trajectories",
        "description_zh": "已验证声明组互斥与无重复轨迹；物理来源真实性由提供方负责，不证明稳定性或业务达标。"}


def inspect_identification_from_artifacts(basis, training, evaluation, *, sample_period_seconds):
    """Internal read-only numerical prerequisites; not public preflight approval.

    Whole-input validation includes evaluation identity/geometry/partition, but
    only training trajectories enter the design SVD. No model is fitted or saved.
    Expose through a bounded CPU worker only, never directly on an HTTP thread.
    """
    from dsnnml.models.reduction.pod_identification import inspect_identification_design

    loaded = load_identification_inputs(basis, training, evaluation, sample_period_seconds=sample_period_seconds)
    report = inspect_identification_design(loaded["arrays"]["basis"], loaded["arrays"]["mean"],
        loaded["data"]["training"], sample_period_seconds=sample_period_seconds)

    def identity(ref):
        return {key: getattr(ref, key) for key in ("artifact_id", "version", "checksum", "metadata")}

    return dict(contract="pod-identification-numerical-inspection-v1", design=report,
        basis=identity(loaded["basis"]),
        training=[identity(ref) for ref in loaded["references"]["training"]],
        evaluation=[identity(ref) for ref in loaded["references"]["evaluation"]],
        estimated_work=loaded["estimated_work"], cross_file_consistency_verified=True,
        training_performed=False, full_execution_verified=False, physical_provenance_verified=False,
        description_zh="整单声明/预算及训练设计数值前提通过；评估数据不参与设计矩阵，未拟合/自由推进或批准交付。")


def verify_identification_from_artifacts(raw, basis, training, evaluation, *, expected_sha256, sample_period_seconds):
    """Revalidate an existing package and pinned sources without fitting/writes.

    Internal bounded-worker operation, NOT an HTTP handler or recovery permit.
    Original source/partition/work limits remain. The caller must additionally
    bind Run/stage/stop/ancestor evidence and recheck bytes at import time.
    """
    from dsnnml.models.reduction.pod_identification_artifact import load_identification_artifact
    from dsnnml.models.reduction.pod_identification_validation import verify_evaluation, verify_fit

    model, manifest = load_identification_artifact(raw, expected_sha256=expected_sha256)
    loaded = load_identification_inputs(basis, training, evaluation, sample_period_seconds=sample_period_seconds)
    report = manifest["report"]

    def identity(ref):
        return {key: getattr(ref, key) for key in ("artifact_id", "version", "checksum", "metadata")}

    expected = {"basis": identity(loaded["basis"]),
                "training": [identity(ref) for ref in loaded["references"]["training"]],
                "coordinates": loaded["coordinates"], "coordinate_frame": loaded["basis"].metadata["coordinate_frame"],
                "estimated_work": loaded["estimated_work"],
                "split_status": "declared_groups_disjoint_and_no_duplicate_trajectories"}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("辨识包与原始固定来源、坐标或累计预算不一致。")
    entries = report["evaluation"]
    if len(entries) != len(loaded["references"]["evaluation"]):
        raise ValueError("辨识包验收来源数量不一致。")
    verify_fit(model, report["fit"], loaded["arrays"]["basis"], loaded["arrays"]["mean"],
               loaded["data"]["training"], sample_period_seconds=sample_period_seconds)
    for entry, ref, data in zip(entries, loaded["references"]["evaluation"], loaded["data"]["evaluation"]):
        if entry["source"] != identity(ref):
            raise ValueError("辨识包验收来源身份不一致。")
        verify_evaluation(model, entry["metrics"], data)
    return {"contract": "pod-identification-state-verification-v1", "artifact_sha256": expected_sha256,
            "model_identity_sha256": model.identity_sha256,
            "training_trajectory_count": len(training), "evaluation_trajectory_count": len(evaluation),
            "fit_state_verified": True, "evaluation_verified": True, "training_performed": False,
            "recovery_authorized": False, "physical_provenance_verified": False}
