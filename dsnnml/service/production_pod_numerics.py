"""Bind bounded no-fit numerical inspection to this order's input observation."""

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.pod_identification_ports import identification_ports
from dsnnml.service.pod_identification_inspection import IdentificationInspectionReport
from dsnnml.service.pod_projection_inspection import ProjectionInspectionReport
from dsnnml.service.pod_projection_worker import (
    ProjectionEvaluationError,
    inspect_identification_isolated,
    inspect_projection_isolated,
)


def _bound_references(node, bindings, observation, ports):
    prefix = node.node_id + "."
    expected, refs = {}, {}
    if set(bindings) != {prefix + port for port in ports}:
        raise ValueError("exact numerical bindings required")
    for port in ports:
        ref = ArtifactRef.from_value(bindings[prefix + port])
        refs[port] = ref
        expected[prefix + port] = dict(binding_name=prefix + port,
            contract_id=ref.metadata["contract_id"], artifact_checksum=ref.checksum)
    evidence = observation["input_evidence"]
    actual = {item["binding_name"]: item for item in evidence}
    if len(actual) != len(evidence) or actual != expected:
        raise ValueError("input observation identity mismatch")
    return refs


def _projection_report(node, bindings, observation):
    refs = _bound_references(node, bindings, observation, ("source", "basis", "trajectory"))
    body = {role: ref.to_dict() for role, ref in refs.items()}
    body["sample_period_seconds"] = node.parameters["sample_period_seconds"]
    report = ProjectionInspectionReport.model_validate(
        inspect_projection_isolated(**body)).model_dump(mode="json")
    dimensions = report["dimensions"]
    n, r, m, p, steps = (dimensions[key] for key in ("states", "pod_modes", "inputs", "outputs", "steps"))
    prefix = node.node_id + "."
    shapes = {"source.A": [n, n], "source.B": [n, m], "source.C": [p, n], "source.D": [p, m],
        "basis.basis": [n, r], "basis.mean": [n], "trajectory.initial_state": [n],
        "trajectory.controls": [steps, m], "trajectory.times_seconds": [steps + 1],
        "trajectory.reference_states": [steps + 1, n], "trajectory.reference_outputs": [steps, p]}
    if (observation["task_dimensions"] != {key: value for key, value in dimensions.items() if key != "steps"}
            or any(type(value) is not int for value in observation["task_dimensions"].values())
            or observation["array_shapes"] != {prefix + key: value for key, value in shapes.items()}
            or any(type(axis) is not int for shape in observation["array_shapes"].values() for axis in shape)
            or report["budget"] != observation["budget_evidence"]
            or report["sample_period_seconds"] != body["sample_period_seconds"]
            or report["artifact_sha256"] != refs["trajectory"].metadata["projection_sha256"]):
        raise ValueError("projection observation geometry, period, budget or identity mismatch")
    for role, ref in refs.items():
        if report[role] != {key: getattr(ref, key) for key in ("artifact_id", "version", "checksum", "metadata")}:
            raise ValueError("projection observation source mismatch")
    return report


def production_pod_numerics(graph, bindings, observation, *, inputs_valid):
    if len(graph.nodes) != 1 or graph.nodes[0].component not in {"PODIdentification", "PODProjection"}:
        return None
    node = graph.nodes[0]
    result = dict(contract="production-pod-numerics-v1", node_id=node.node_id,
        component=node.component, status="not_applicable", report=None, error_codes=[],
        numerical_prerequisites_verified=False, projection_artifact_identity_verified=False, full_execution_verified=False,
        description_zh="前置输入检查未通过或未完成，本次没有启动POD数值前提检查。")
    if (not inputs_valid or not observation or observation.get("status") != "passed"
            or observation.get("cross_file_consistency_verified") is not True):
        return result
    try:
        if observation["node_id"] != node.node_id or observation["component"] != node.component:
            raise ValueError("input observation node mismatch")
        if node.component == "PODProjection":
            report = _projection_report(node, bindings, observation)
            result.update(status="passed", report=report, numerical_prerequisites_verified=True,
                projection_artifact_identity_verified=True,
                description_zh="本次订单固定输入、投影数值前提及实际包身份核验通过；未拟合/推进/评估或批准完整执行。")
            return result
        groups = identification_ports(node.input_ports)
        ports = ["basis"] + groups["training"] + groups["evaluation"]
        refs = _bound_references(node, bindings, observation, ports)
        body = dict(basis=refs["basis"].to_dict(),
            training=[refs[port].to_dict() for port in groups["training"]],
            evaluation=[refs[port].to_dict() for port in groups["evaluation"]],
            sample_period_seconds=node.parameters["sample_period_seconds"])
        report = IdentificationInspectionReport.model_validate(
            inspect_identification_isolated(**body)).model_dump(mode="json")
        design, dims = report["design"], observation["task_dimensions"]
        if (design["design_width"] != dims["pod_modes"] + dims["inputs"] + 1
                or design["design_rank"] != design["design_width"]
                or design["transition_count"] != sum(dims["training_trajectory_steps"])
                or design["trajectory_count"] != len(groups["training"])
                or design["sample_period_seconds"] != body["sample_period_seconds"]
                or report["estimated_work"] != observation["budget_evidence"]["estimated_work"]):
            raise ValueError("numerical observation geometry mismatch")
        for role in ("basis", "training", "evaluation"):
            source_refs = [body[role]] if role == "basis" else body[role]
            observed_refs = [report[role]] if role == "basis" else report[role]
            if observed_refs != [{key: ref[key] for key in ("artifact_id", "version", "checksum", "metadata")}
                                 for ref in source_refs]:
                raise ValueError("numerical observation source mismatch")
        result.update(status="passed", report=report, numerical_prerequisites_verified=True,
            description_zh="本次整单绑定下的固定基底正交及训练设计矩阵检查通过；未拟合/自由推进或批准完整执行。")
    except ProjectionEvaluationError as exc:
        pending = exc.code in {"POD_IDENTIFICATION_INSPECTION_BUSY", "POD_IDENTIFICATION_INSPECTION_TIMEOUT",
                              "POD_PROJECTION_INSPECTION_BUSY", "POD_PROJECTION_INSPECTION_TIMEOUT"}
        result.update(status="warning" if pending else "failed", error_codes=[exc.code],
            description_zh="数值检查繁忙或超时，本次未核验，不自动重试。" if pending else
                "固定来源或数值前提检查失败，不使用部分数值报告。")
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        result.update(status="failed", error_codes=["POD_NUMERICAL_EVIDENCE_MISMATCH"],
            description_zh="数值报告与本次订单来源、尺寸、时间或预算观察不一致，不使用该报告。")
    return result
