"""Coverage over checksum-pinned condition rows from existing field datasets."""

from dsnnml.analysis.coverage_report import coverage_report
from dsnnml.service.pod_projection_execution import _numeric_npz, _read, _reference
from dsnnml.service.sensitivity_source import _digest

_MEMBERS = {
    "annulus-field-pairs-v1": ("conditions", "fields"),
    "temporal-field-surrogate-v1": ("conditions", "coarse_fields", "dense_fields", "coarse_coords", "dense_coords"),
    "offline-control-v1": ("A", "B", "train_initial_states", "validation_initial_states", "test_initial_states"),
}
_LIMIT = 8 * 1024 * 1024


def evaluate_coverage_source(artifact, columns, row_start, row_stop, parameters, member="conditions", *, read_guard=None):
    ref = _reference(artifact, "dataset", "npz")
    contract = ref.metadata.get("contract_id")
    if not isinstance(contract, str) or contract not in _MEMBERS or set(ref.metadata) != {"contract_id"}:
        raise ValueError("coverage source requires an explicit supported dataset contract")
    allowed = _MEMBERS[contract][2:] if contract == "offline-control-v1" else ("conditions",)
    if not isinstance(member, str) or member not in allowed:
        raise ValueError("selected coverage member is not allowed for this dataset contract")
    if (not isinstance(columns, list) or not 1 <= len(columns) <= 16
            or any(type(c) is not int or c < 0 for c in columns) or len(set(columns)) != len(columns)):
        raise ValueError("columns must contain 1..16 unique nonnegative integer indices")
    if (type(row_start) is not int or type(row_stop) is not int
            or not 0 <= row_start < row_stop or row_stop - row_start > 4096):
        raise ValueError("explicit row interval must select 1..4096 rows")
    if not isinstance(parameters, dict) or "samples" in parameters:
        raise ValueError("source coverage parameters must not contain inline samples")
    from dsnnml.inference.storage_scope import require_independent_path

    guard = read_guard or require_independent_path
    local = ref.local_uri_path()
    if local is not None:
        guard(local)
    raw = _read(ref, _LIMIT)
    arrays = _numeric_npz(raw, {name: 2 for name in _MEMBERS[contract]}, byte_limit=_LIMIT,
                          element_limit=500000, axis_limit=65536)
    if contract == "offline-control-v1":
        from dsnnml.training.sac_offline import load_control_environment_bytes

        # Header/element checks above bound allocation before the training
        # loader applies actual simulator dimensions, stability and split rules.
        arrays = load_control_environment_bytes(raw)
    else:
        fields = ("fields",) if contract == "annulus-field-pairs-v1" else ("coarse_fields", "dense_fields")
        if any(arrays[name].shape[0] != len(arrays["conditions"]) for name in fields):
            raise ValueError("condition and field sample counts must match")
    conditions = arrays[member]
    if row_stop > len(conditions) or max(columns) >= conditions.shape[1]:
        raise ValueError("requested rows or columns exceed the actual matrix")
    result = coverage_report(conditions[row_start:row_stop, columns].tolist(), **parameters)
    result["limitations_zh"][0] = "本报告绑定来源文件摘要及显式条件行列选择，不认证实际训练切分，也不替代完整数据集预检。"
    if contract == "offline-control-v1":
        result["limitations_zh"][0] = "仅统计显式选择的SAC初始状态成员（按训练加载器float32数值），不是策略执行轨迹覆盖；未绑定实际训练Run。"
    # Re-read the pinned file after calculation; do not hand off a report if
    # the external materialization changed while this request was executing.
    if local is not None:
        guard(local)
    if _read(ref, _LIMIT) != raw:
        raise ValueError("coverage source changed during analysis")
    if local is not None:
        guard(local)
    report = {"contract": "service-coverage-source-v1", "coverage": result,
              "source": {"artifact_id": ref.artifact_id, "version": ref.version,
                         "checksum": ref.checksum, "contract_id": contract,
                         "member": member, "columns": list(columns),
                         "row_start": row_start, "row_stop": row_stop,
                         "source_shape": list(conditions.shape), "size_bytes": len(raw)},
              "dataset_contract_verified": False, "training_split_verified": False,
              "persisted": False, "created_jobs": 0}
    report["report_sha256"] = _digest(report)
    return report
