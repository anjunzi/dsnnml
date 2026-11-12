"""Bounded POD input consistency and geometry, without numerical execution.

General validation covers individual files. The shared whole-input observation
checks declarations/alignment/budgets, not complete numerical admission.
"""

import threading
import zipfile

_SLOT = threading.BoundedSemaphore(1)


def production_pod_observations(graph, bindings):
    if len(graph.nodes) != 1 or graph.nodes[0].component not in {"PODProjection", "PODIdentification"}:
        return None
    node = graph.nodes[0]
    result = dict(contract="pod-input-observations-v1", node_id=node.node_id, component=node.component,
        status="warning", task_dimensions={}, input_evidence=[], array_shapes={}, error_codes=[],
        cross_file_consistency_verified=False, cross_file_checks=[], budget_evidence={},
        numerical_admission_verified=False, projection_artifact_identity_verified=False,
        description_zh="尚未取得专用POD输入观察。",
        limitations=["只观察固定输入尺寸、绑定及已有读取前置规则，不执行投影、辨识、推进或评估。",
            "基底正交、设计矩阵秩/条件数、投影包身份及误差仍由原数值执行核验，不能据Shape批准生产。",
            "源/基底/轨迹使用原本地文件、SHA256、NPY头、字节/轴/元素预算，不读取网络路径或对象数组。",
            "通用datasets检查单文件；本观察补充整单声明/对齐/原预算，不证明数值资格，submission_ready仍不因此放行。"])
    if not _SLOT.acquire(blocking=False):
        result.update(error_codes=["POD_SHAPE_OBSERVATION_BUSY"], description_zh="已有POD尺寸观察执行中；不排队或自动重试。")
        return result
    try:
        _observe(node, bindings, result)
        result.update(status="passed", cross_file_consistency_verified=True,
                      description_zh="已核对固定文件间声明、尺寸/时间及适用整批预算；未拟合/投影，不是完整数值准入。")
    except (ValueError, TypeError, KeyError, IndexError, OSError, OverflowError, EOFError, zipfile.BadZipFile):
        # Fail atomically; no partial success, sensitive file paths or raw bytes.
        result.update(status="warning", task_dimensions={}, input_evidence=[], array_shapes={},
            cross_file_consistency_verified=False, cross_file_checks=[], budget_evidence={},
            error_codes=["POD_SHAPE_OBSERVATION_INVALID"], description_zh="专用输入的摘要、合同、分组、尺寸或预算检查未通过；不使用部分观察。")
    finally:
        _SLOT.release()
    return result


def _observe(node, bindings, result):
    from dsnnml.domain.pod_identification_ports import identification_ports

    prefix = node.node_id + "."
    if set(bindings) != {prefix + port for port in node.input_ports}:
        raise ValueError("exact input bindings required")
    period = node.parameters["sample_period_seconds"]

    def record(port, ref, arrays):
        result["input_evidence"].append(dict(binding_name=prefix + port,
            contract_id=ref.metadata["contract_id"], artifact_checksum=ref.checksum))
        result["array_shapes"].update({prefix + port + "." + name: list(value.shape) for name, value in arrays.items()})

    if node.component == "PODIdentification":
        from dsnnml.service.pod_identification_execution import load_identification_inputs

        groups = identification_ports(node.input_ports)
        loaded = load_identification_inputs(bindings[prefix + "basis"],
            [bindings[prefix + port] for port in groups["training"]],
            [bindings[prefix + port] for port in groups["evaluation"]], sample_period_seconds=period)
        n, r = loaded["arrays"]["basis"].shape
        first = loaded["data"]["training"][0]
        result["task_dimensions"] = dict(states=n, pod_modes=r, inputs=first["controls"].shape[1],
            outputs=first["outputs"].shape[1],
            training_trajectory_steps=[len(value["controls"]) for value in loaded["data"]["training"]])
        record("basis", loaded["basis"], loaded["arrays"])
        for role in ("training", "evaluation"):
            for port, ref, arrays in zip(groups[role], loaded["references"][role], loaded["data"][role]):
                record(port, ref, arrays)
        from dsnnml.service.pod_identification_contracts import (
            TOTAL_ELEMENT_LIMIT,
            TOTAL_ESTIMATED_WORK_LIMIT,
        )

        total = sum(value.size for value in loaded["arrays"].values())
        total += sum(value.size for role in ("training", "evaluation")
                     for arrays in loaded["data"][role] for value in arrays.values())
        result["cross_file_checks"] = ["精确绑定及固定摘要", "有序坐标和单位", "各轨迹维度及固定时间网格",
                                       "声明训练/验收组互斥及基底来源仅来自训练", "无重复ID/字节/数值轨迹",
                                       "整批输入元素和拟合/验收运算估算预算"]
        result["budget_evidence"] = dict(input_elements=total, input_element_limit=TOTAL_ELEMENT_LIMIT,
            estimated_work=loaded["estimated_work"], estimated_work_limit=TOTAL_ESTIMATED_WORK_LIMIT)
    else:
        from dsnnml.service.pod_projection_build import load_projection_inputs
        from dsnnml.service.pod_projection_execution import load_projection_trajectory

        loaded = load_projection_inputs(bindings[prefix + "source"], bindings[prefix + "basis"])
        fixed, matrices = loaded["fixed"], loaded["matrices"]
        n, r = fixed["basis"].shape
        m, p = matrices["B"].shape[1], matrices["C"].shape[0]
        checked = load_projection_trajectory(bindings[prefix + "trajectory"], source_metadata=loaded["source_meta"],
            states=n, rank=r, inputs=m, outputs=p, sample_period_seconds=period)
        trajectory, arrays = checked["reference"], checked["arrays"]
        result["task_dimensions"] = dict(states=n, pod_modes=r, inputs=m, outputs=p)
        record("source", loaded["source_ref"], matrices)
        record("basis", loaded["basis_ref"], fixed)
        record("trajectory", trajectory, arrays)
        result["cross_file_checks"] = ["精确绑定及固定摘要", "源/基底/轨迹有序坐标和单位",
                                       "T控制/T+1状态/T输出对齐", "固定时间网格及参考初态", "原推进返回元素及运算估算预算"]
        result["budget_evidence"] = checked["budget"]
        result["limitations"].append("projection_sha256仅检查声明格式，不构建/比对最终ZIP；投影数值计算仍需原执行器重验。")
