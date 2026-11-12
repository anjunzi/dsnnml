"""Summarize this call's POD pre-submission evidence, without I/O or execution.

Consumes only reports produced by the service in this validation call. This is
not a reusable admission token; original submission/execution still revalidate.
"""

from dsnnml.domain.artifacts import ArtifactRef


def production_pod_qualification(graph, bindings, datasets, observation, numerical, *, inputs_valid):
    if len(graph.nodes) != 1 or graph.nodes[0].component not in {"PODProjection", "PODIdentification"}:
        return None
    node = graph.nodes[0]
    expected = {node.node_id + "." + port for port in node.input_ports}
    pending = ["execution", "trajectory_accuracy", "acceptance", "delivery"]
    details = dict(scope="submission_prerequisites_only", node_id=node.node_id, component=node.component,
        prerequisites_verified=False, verified_bindings=[], unresolved_bindings=sorted(bindings),
        execution_checks_pending=pending, full_execution_verified=False,
        physical_provenance_verified=False, reusable_authorization=False)
    result = dict(name="pod_submission", status="warning", details=details,
        description_zh="POD提交前必要证据未齐；不能用Shape、单文件或旧报告代替本次数值检查。")
    if not inputs_valid:
        result.update(status="failed", description_zh="本次订单存在阻断项，不授予POD提交前资格。")
        return result
    if not observation or not numerical:
        return result
    if (observation.get("status") != "passed" or observation.get("cross_file_consistency_verified") is not True
            or numerical.get("status") != "passed" or numerical.get("numerical_prerequisites_verified") is not True
            or not isinstance(numerical.get("report"), dict)
            or numerical.get("full_execution_verified") is not False):
        return result
    if node.component == "PODProjection" and numerical.get("projection_artifact_identity_verified") is not True:
        return result
    # The numerical adapter has already bound dimensions, budgets and source
    # identities. Here join its result with exact successful single-file reports;
    # do not recompute numerics or change what those earlier stages verified.
    try:
        if set(bindings) != expected or len(datasets) != len(expected):
            return result
        if any(report.get("node_id") != node.node_id or report.get("component") != node.component
               for report in (observation, numerical)):
            return result
        by_binding = {report["binding_name"]: report for report in datasets}
        if set(by_binding) != expected:
            return result
        for name in expected:
            ref, report = ArtifactRef.from_value(bindings[name]), by_binding[name]
            if (report.get("valid") is not True or report.get("contract_id") != ref.metadata["contract_id"]
                    or report.get("artifact_checksum") != ref.checksum or report.get("artifact_id") != ref.artifact_id
                    or report.get("observed", {}).get("validation_scope") != "single_file_only"
                    or any(item.get("severity") == "issue" for item in report.get("findings", []))):
                return result
    except (ValueError, TypeError, KeyError):
        return result
    details.update(prerequisites_verified=True, verified_bindings=sorted(expected), unresolved_bindings=[])
    result.update(status="passed",
        description_zh="本次POD固定输入、整单一致性及适用数值前提均已核验，可尝试提交；执行结果、误差、验收和交付仍待，来源真实性须外部确认。")
    return result
