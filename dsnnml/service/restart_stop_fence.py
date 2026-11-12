"""Fail-closed ordinary restart fence, not a stopped-process credential.

Dedicated POD/import/search/control contracts retain their own admission.
There is deliberately no API to clear this fence or infer stop from a PID.
"""

FIELD = "restart_stop_unverified"
ORPHAN_ERROR = "服务重启前被中断（孤儿任务，无 worker 接管）"


def uses_dedicated_authority(order):
    from dsnnml.service.onnx_process_authority import applies
    if applies(order) or "training_control" in order:
        return True
    nodes = order.get("recipe_snapshot", {}).get("nodes", [])
    return len(nodes) == 1 and (
        nodes[0].get("component") in {"PODProjection", "PODIdentification"}
        or (nodes[0].get("component") in {"CNNFieldEncoder", "TransformerAnomalyDetector"}
            and isinstance(nodes[0].get("parameters", {}).get("hpo"), dict)))


def require_unfenced(repository, run_id, order, *, require_authority=False):
    """Re-read durable ancestry at admission and dispatch; never clear evidence."""
    if uses_dedicated_authority(order):
        return
    from dsnnml.service import ordinary_process_authority as ordinary
    initial = repository.get_run_with_order(run_id)
    if require_authority or initial and any(k in initial['run'] for k in (ordinary.FIELD, ordinary.REQUIRED)):
        return ordinary.prepare_recovery(repository, run_id, order)
    from dsnnml.service.job_manager import RecoveryStopUnverifiedError
    seen = set()
    while run_id:
        if run_id in seen or len(seen) >= 64:
            raise RecoveryStopUnverifiedError("恢复祖先链无法核实；停止证明不足，拒绝恢复。")
        seen.add(run_id)
        record = repository.get_run_with_order(run_id)
        if record is None:
            raise RecoveryStopUnverifiedError("恢复来源权威记录缺失；停止证明不足，拒绝恢复。")
        run = record["run"]
        # Historical orphan text is a negative observation, never fabricated
        # positive authority; do not migrate or re-sign old records.
        if FIELD in run or run.get("error") == ORPHAN_ERROR:
            raise RecoveryStopUnverifiedError(
                "原任务或祖先曾因服务重启中断，缺少可信停止凭据；拒绝恢复，不自动重新训练。")
        run_id = run.get("source_job_id")
