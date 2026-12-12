"""Read-only coverage bound to an owned successful SAC Run's data pool."""

from copy import deepcopy

from dsnnml.service.coverage_source import evaluate_coverage_source
from dsnnml.service.sac_parent_authority import inspect_sac_parent_files
from dsnnml.service.sac_parent_preview import sac_parent_preview
from dsnnml.service.sensitivity_source import _digest


def evaluate_sac_run_coverage(repository, jobs_root, job_id, *, environment_sha256,
                              member, columns, row_start, row_stop, parameters, read_guard=None):
    from dsnnml.inference.storage_scope import require_independent_path

    guard = read_guard or require_independent_path
    original = repository.get_run_with_order(job_id)
    observed = sac_parent_preview(repository, jobs_root, job_id, read_guard=guard)
    if observed["environment_sha256"] != environment_sha256:
        raise ValueError("requested environment differs from verified Run source")
    order = original["order"]
    node = order["recipe_snapshot"]["nodes"][0]
    artifact = deepcopy(order["data_bindings"][node["node_id"] + ".environment"])
    if artifact["checksum"] != "sha256:" + environment_sha256:
        raise ValueError("order differs from verified environment")
    # Semantics are checked by the owned Run preview, not user-supplied analysis
    # metadata. The file adapter needs only its exact numeric format declaration.
    artifact["metadata"] = {"contract_id": "offline-control-v1"}
    artifact["format"] = "npz"
    source = evaluate_coverage_source(artifact, columns, row_start, row_stop, parameters, member, read_guard=guard)
    refreshed = inspect_sac_parent_files(repository, jobs_root, job_id, read_guard=guard)
    if (repository.get_run_with_order(job_id) != original
            or any(refreshed[k] != observed[k] for k in refreshed)):
        raise ValueError("Run authority or completed artifacts changed during coverage analysis")
    result = {"contract": "service-sac-run-coverage-v1", "source_report": source,
              "run_binding": {"job_id": job_id, "order_id": observed["order_id"],
                              "execution_fingerprint": observed["execution_fingerprint"],
                              "environment_sha256": environment_sha256,
                              "model_sha256": observed["artifact_sha256"]["model"],
                              "control_semantics_sha256": observed["control_semantics_sha256"],
                              "order_sha256": _digest(order)},
              "training_pool_binding_verified": member == "train_initial_states",
              "visited_states_verified": False, "persisted": False, "created_jobs": 0,
              "limitations_zh": ["已核对成功Run的订单、完成阶段及数值快照与来源环境的一致性，不是重新训练或推理。",
                                  "覆盖对象为所选初始状态池的行列子集，不是实际episode抽取起点或策略访问轨迹。",
                                  "验证/测试成员不是训练池；绑定证据不代表模型精度、业务授权或上线资格。"]}
    result["report_sha256"] = _digest(result)
    return result
