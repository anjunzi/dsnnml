"""Single-file POD inspection, not whole-order or numerical admission.

Public callers use the bounded reporting wrapper, not this internal function.
Reuse the executors' bounded, checksum-pinned reader; never fit, project, load a
model bundle, or infer physical truth from provider declarations.
"""

import math
import re

import numpy as np

from dsnnml.models.reduction.pod_identification import _times
from dsnnml.models.reduction.pod_projection_artifact import _coordinates, _text
from dsnnml.service.pod_dataset_validation import POD_DATASET_CONTRACTS
from dsnnml.service.pod_identification_contracts import reader_spec
from dsnnml.service.pod_projection_contracts import npz_spec
from dsnnml.service.pod_projection_execution import _numeric_npz, _read, _reference


def inspect_pod_dataset(contract_id, artifact, *, sample_period_seconds=None):
    """Return JSON-safe facts about one file, or raise ValueError/TypeError.

    Trajectories require an explicit sampling period. Passed inspection does
    not establish orthogonality, identifiable dynamics, partition independence,
    shared coordinates, aggregate budgets, or projection bundle identity.
    """
    if contract_id not in POD_DATASET_CONTRACTS:
        raise ValueError("不支持的专用POD数据合同。")
    trajectory = contract_id.endswith("trajectory-v1")
    period = None
    if trajectory:
        if isinstance(sample_period_seconds, bool) or not isinstance(sample_period_seconds, (int, float)):
            raise ValueError("轨迹检查须显式提供有限正数采样周期秒。")
        try:
            period = float(sample_period_seconds)
        except (ValueError, OverflowError) as exc:
            raise ValueError("轨迹采样周期超出有限数值范围。") from exc
        if not math.isfinite(period) or period <= 0:
            raise ValueError("轨迹采样周期必须为有限正数秒。")

    ref = _reference(artifact, "dataset", "npz")
    meta = ref.metadata
    if meta.get("contract_id") != contract_id:
        raise ValueError("请求合同必须与制品固定声明一致。")
    if contract_id.startswith("pod-identification-"):
        spec = reader_spec(contract_id)
        fields = {"contract_id", "coordinate_frame", "states"}
        fields.update({"controls", "outputs", "group_id", "role", "time_unit",
                       "control_hold", "output_alignment"} if trajectory else {"fit_group_ids"})
    else:
        descriptor = npz_spec(contract_id)
        fields = set(descriptor["metadata_fields"])
        spec = {key: descriptor[key] for key in ("dimensions", "byte_limit", "element_limit", "axis_limit")}
    if set(meta) != fields:
        raise ValueError("POD文件元数据字段缺失或包含额外声明。")
    _text(ref.version)
    _text(meta["coordinate_frame"])
    raw = _read(ref, spec["byte_limit"])
    arrays = _numeric_npz(raw, **spec)
    dimensions = _dimensions(contract_id, arrays)
    _coordinates(meta["states"], dimensions["states"])
    if "inputs" in dimensions:
        _coordinates(meta["controls"], dimensions["inputs"])
        _coordinates(meta["outputs"], dimensions["outputs"])
    if contract_id == "pod-identification-basis-v1":
        groups = meta["fit_group_ids"]
        if not isinstance(groups, list) or not 1 <= len(groups) <= 128:
            raise ValueError("辨识基底须声明1至128个训练来源组。")
        for group in groups:
            _text(group)
        if len(set(groups)) != len(groups):
            raise ValueError("辨识基底拟合来源组不得重复。")
    if trajectory:
        if (meta["time_unit"] != "s" or meta["control_hold"] != "zero_order"
                or meta["output_alignment"] != "interval_start"):
            raise ValueError("轨迹须声明秒、零阶保持及区间起点输出。")
        _times(arrays["times_seconds"], dimensions["trajectory_steps"], period)
        if contract_id == "pod-identification-trajectory-v1":
            _text(meta["group_id"])
            if meta["role"] not in ("training", "evaluation"):
                raise ValueError("辨识轨迹角色须为training或evaluation。")
        else:
            digest = meta["projection_sha256"]
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError("投影轨迹须声明小写SHA256；摘要声明不等于投影包已核验。")
            if not np.array_equal(arrays["initial_state"], arrays["reference_states"][0]):
                raise ValueError("参考轨迹首行须与全阶初态一致。")
    return {
        "contract_id": contract_id, "artifact_id": ref.artifact_id,
        "artifact_checksum": ref.checksum, "size_bytes": len(raw),
        "array_shapes": {name: list(value.shape) for name, value in arrays.items()},
        "task_dimensions": dimensions, "sampling_period_verified": trajectory,
        "sample_period_seconds": period, "single_file_verified": True,
        "cross_file_consistency_verified": False, "numerical_admission_verified": False,
        "projection_artifact_identity_verified": False, "physical_provenance_verified": False,
        "limitations_zh": [
            "仅核对单文件摘要、存储预算、数组、声明及内部尺寸；不证明整单可提交。",
            "跨文件坐标、组隔离、数值重复及累计预算须由整单读取器重验。",
            "正交性、可辨识性、条件数、投影包身份及业务效果仍由专项执行和验收核验。",
        ],
    }


def _dimensions(contract, arrays):
    if contract.endswith("basis-v1"):
        n, r = arrays["basis"].shape
        if not 1 <= n <= 2048 or not 1 <= r <= min(n, 256) or arrays["mean"].shape != (n,):
            raise ValueError("基底/均值维度不匹配或超过固定预算。")
        return dict(states=n, pod_modes=r)
    if contract == "pod-continuous-source-v1":
        n, m, p = arrays["A"].shape[0], arrays["B"].shape[1], arrays["C"].shape[0]
        shapes = dict(A=(n, n), B=(n, m), C=(p, n), D=(p, m))
    else:
        count, m = arrays["controls"].shape
        state_name = "states" if contract == "pod-identification-trajectory-v1" else "reference_states"
        output_name = "outputs" if state_name == "states" else "reference_outputs"
        n, p = arrays[state_name].shape[1], arrays[output_name].shape[1]
        shapes = {state_name: (count + 1, n), output_name: (count, p), "times_seconds": (count + 1,)}
        if state_name == "reference_states":
            shapes["initial_state"] = (n,)
        if not 1 <= count <= 10000:
            raise ValueError("轨迹转移步数超过固定预算。")
    if (not 1 <= n <= 2048 or not 1 <= m <= 128 or not 1 <= p <= 512
            or any(arrays[key].shape != shape for key, shape in shapes.items())):
        raise ValueError("源算子或轨迹内部维度不匹配或超过固定预算。")
    result = dict(states=n, inputs=m, outputs=p)
    if contract != "pod-continuous-source-v1":
        result["trajectory_steps"] = count
    return result
