"""Adapt already-observed production data to the public pure Shape kernels.

No artifact paths, file readers, model construction, device discovery or dispatch.
This explanation does not replace the existing production admission validators.
"""

import copy

from dsnnml.domain.cnn_geometry import ALL_AXES
from dsnnml.domain.graph_shapes import infer_graph_shapes
from dsnnml.domain.image_classification import COMPONENT as IMAGE_COMPONENT
from dsnnml.domain.image_classification import DATA_CONTRACT as IMAGE_DATA_CONTRACT
from dsnnml.domain.model_shapes import infer_model_shapes
from dsnnml.domain.reduction_geometry import snapshot_training_rows
from dsnnml.domain.transformer_architecture import STRUCTURAL_FIELDS as TRANSFORMER_FIELDS


class MissingShapeObservation(ValueError):
    pass


def production_shape_report(graph, dataset_reports, source_observations=None, specialized_observation=None):
    """Use only successful, exact-binding reports from this preflight request.

    The HTTP caller supplies these reports internally, never from a user field.
    Static limits can be narrower than production limits: unresolved Shape is
    advisory, while the original graph/data/runtime checks still block errors.
    """
    result = dict(contract="production-shapes-v1", status="warning", scope="none", node_id=None,
        report=None, task_dimensions={}, input_shapes={}, dataset_evidence=[], source_evidence=[], specialized_observation=None,
        ignored_parameters={},
        unresolved_fields=[], description_zh="尚未完成静态解释。", side_effects=False, dispatch_authorized=False,
        limitations=["Shape是对原配方及本次已观察尺寸的解释，不能替代正式生产准入或执行重验。",
            "B保留调用批量符号，不把数据行数或训练batch_size当成模型调用批量；未知拟合秩不猜值。",
            "仅消费本次成功的数据预检观察，不从ArtifactRef.metadata读取伪造尺寸，不新增文件/来源读取。",
            "静态解释范围/预算可能窄于原生产能力；未解释项返回warning，不据此放宽或收紧原提交权限。",
            "单模型结构报告不代表全部训练/评估/导出调用；scope和mode明确选用的已有调用。"])
    evidence = {}
    try:
        nodes = graph.nodes
        components = {node.component for node in nodes}
        allowed_bindings = {node.node_id + "." + port for node in nodes for port in node.input_ports}
        for report in dataset_reports:
            if report.get("valid") is not True or report.get("binding_name") not in allowed_bindings:
                continue
            name = report["binding_name"]
            if name in evidence:
                raise ValueError("本次预检包含重复绑定观察，不能静默覆盖。")
            evidence[name] = report

        def observe(binding, contract):
            entry = evidence.get(binding)
            if entry is None or entry.get("contract_id") != contract:
                return None
            observed = entry.get("observed")
            if not isinstance(observed, dict):
                raise ValueError("数据预检observed结构无效。")
            record = dict(binding_name=binding, contract_id=contract, artifact_checksum=entry.get("artifact_checksum", ""))
            if record not in result["dataset_evidence"]:
                result["dataset_evidence"].append(record)
            return observed

        def require(observed, key, location):
            if observed is None or key not in observed:
                raise MissingShapeObservation(location + "." + key)
            return observed[key]

        def member(observed, key, location):
            members = require(observed, "members", location)
            if not isinstance(members, dict) or key not in members or not isinstance(members[key], dict):
                raise MissingShapeObservation(location + ".members." + key)
            shape = members[key].get("shape")
            if (not isinstance(shape, list) or any(type(axis) is not int or axis < 0 for axis in shape)):
                raise ValueError("数据预检数组尺寸无效：" + location + ".members." + key)
            return list(shape)

        dims, declared, sources = {}, {}, None
        fixed = (components in ({"LSTMBlackbox"}, {"LSTMBlackbox", "PINNConstraint"}, {"FieldSurrogate"},
                   {"PODReducer", "LSTMBlackbox", "PODDecoder"}, {"JointTemporalField"},
                   {"CNNFieldEncoder", "LSTMBlackbox"})
                 or {"PODReducer", "GNNTopologyModel", "PODDecoder"} <= components)
        if fixed:
            result["scope"] = "graph"
            if components == {"CNNFieldEncoder", "LSTMBlackbox"}:
                result["source_evidence"] = copy.deepcopy((source_observations or {}).get("evidence", []))
                sources = copy.deepcopy((source_observations or {}).get("source_models"))
                if not sources:
                    raise MissingShapeObservation("source_models.CNN来源完整结构（未取得本次成功的来源观察）")
                node = next(node for node in nodes if node.component == "CNNFieldEncoder")
                binding = node.node_id + ".training_data"
                observed = observe(binding, "cnn-grid-sequence-v1")
                for key in ("grids", "targets"):
                    declared[binding + "." + key] = copy.deepcopy(require(observed, key + "_shape", binding))
                for key in ("times", "trajectory_ids", "split"):
                    declared[binding + "." + key] = [require(observed, "frames", binding)]
            elif components == {"FieldSurrogate"}:
                node = nodes[0]
                binding = node.node_id + ".training_data"
                observed = observe(binding, "temporal-field-surrogate-v1")
                for key in ("conditions", "coarse_fields", "dense_fields", "coarse_coords", "dense_coords"):
                    declared[binding + "." + key] = member(observed, key, binding)
            elif "GNNTopologyModel" in components:
                for component, port, array in (("PODReducer", "snapshots", "fields"), ("GNNTopologyModel", "conditions", "conditions")):
                    node = next(node for node in nodes if node.component == component)
                    binding = node.node_id + "." + port
                    observed = observe(binding, "annulus-field-pairs-v1")
                    if observed is not None:
                        declared[binding] = member(observed, array, binding)
            elif "PODReducer" in components or "JointTemporalField" in components:
                joint = "JointTemporalField" in components
                node = next(node for node in nodes if node.component == ("JointTemporalField" if joint else "PODReducer"))
                binding = node.node_id + (".training_data" if joint else ".snapshots")
                observed = observe(binding, "same-grid-temporal-v1")
                if observed is not None:
                    shape = require(observed, "snapshots_shape", binding)
                    declared[binding + ".snapshots"] = copy.deepcopy(shape)
                    declared[binding + ".times"] = [shape[0]]
            else:
                node = next(node for node in nodes if node.component == "LSTMBlackbox")
                binding = node.node_id + ".training_data"
                observed = observe(binding, "timeseries-supervised-v1")
                if observed is not None:
                    rows = require(observed, "rows", binding)
                    for key in ("input_variables", "output_variables"):
                        declared[binding + "." + key] = [rows, len(node.parameters[key])]
            result["task_dimensions"], result["input_shapes"] = dims, declared
            result["report"] = infer_graph_shapes(graph.to_dict(), dims, declared, source_models=sources)
        elif len(nodes) == 1:
            node = nodes[0]
            component, parameters = node.component, node.parameters
            result.update(scope="model", node_id=node.node_id)
            mode, fields = "forward", set()
            port = node.input_ports[0] if node.input_ports else ""
            binding = node.node_id + "." + port
            if component == "CNNFieldEncoder":
                fields = {"input_variables", "output_variables", "channels", "kernel_size", "component_definition"} | ALL_AXES
                observed = observe(binding, "grid-supervised-v1")
                if observed is not None:
                    dims["spatial_shape"] = member(observed, "train_grids", binding)[2:]
            elif component == IMAGE_COMPONENT:
                observed = observe(binding, IMAGE_DATA_CONTRACT)
                if require(observed, "image_shape", binding) != [3, 32, 32]:
                    raise ValueError("图像预检的 RGB 尺寸与固定分类结构不匹配。")
            elif component == "TransformerAnomalyDetector":
                fields = {"sensor_variables", "seq_len", "component_definition", *TRANSFORMER_FIELDS}
                observed = observe(binding, "window-anomaly-search-v1" if "hpo" in parameters else "window-anomaly-v1")
                if observed is not None:
                    dims["sequence_length"] = require(observed, "seq_len", binding)
            elif component in {"PODReducer", "DMDReducer"}:
                fields = {"n_modes", "energy_threshold", "component_definition"}
                if component == "DMDReducer":
                    fields.add("dt")
                    mode = "predict"
                observed = observe(binding, "field-snapshots-v1")
                columns = require(observed, "field_columns", binding)
                dims["features"] = len(columns)
                samples = require(observed, "rows", binding)
                dims["fit_samples"] = snapshot_training_rows(samples, component)
                if component == "DMDReducer":
                    # Actual holdout evaluation predicts from origin through N,
                    # then slices the holdout; never use total N as fit samples.
                    dims["prediction_steps"] = samples
            elif component == "RBFLifter":
                fields = {"c", "ridge", "component_definition"}
                observed = observe(binding, "rbf-interpolation-v1")
                for target, source in (("source_points", "source_points"), ("target_points", "target_points"),
                                       ("coordinate_dim", "coordinate_dimensions"), ("fit_samples", "fit_samples")):
                    dims[target] = require(observed, source, binding)
            elif component in {"KrylovReducer", "BalancedTruncationReducer"}:
                fields = {"order", "component_definition"} | ({"expansion_point"} if component == "KrylovReducer" else set())
                mode = "reduce"
                observed = observe(binding, "continuous-lti-v1")
                for key in ("states", "inputs", "outputs"):
                    dims[key] = require(observed, key, binding)
            elif component == "SACAgent":
                fields, mode = {"hidden", "component_definition"}, "networks"
                observed = observe(binding, "offline-control-v1")
                dims["state_dim"] = require(observed, "states", binding)
                dims["action_dim"] = require(observed, "actions", binding)
            elif component == "ModalTruncationCompensator":
                fields = {"n_low", "hidden"}
                observed = observe(binding, "modal-supervision-npz-v1")
                basis = require(observed, "basis_shape", binding)
                dims.update(features=basis[0], pod_modes=basis[1])
            elif component in {"PODProjection", "PODIdentification"}:
                result["specialized_observation"] = copy.deepcopy(specialized_observation)
                if (not isinstance(specialized_observation, dict)
                        or specialized_observation.get("contract") != "pod-input-observations-v1"
                        or specialized_observation.get("status") != "passed"
                        or specialized_observation.get("component") != component
                        or specialized_observation.get("node_id") != node.node_id):
                    raise MissingShapeObservation(component + ".专用基底/源算子/轨迹尺寸（缺少本次成功观察）")
                fields = {"sample_period_seconds"}
                mode = "project" if component == "PODProjection" else "identify"
                dims = copy.deepcopy(specialized_observation["task_dimensions"])
                result["dataset_evidence"] = copy.deepcopy(specialized_observation["input_evidence"])
            else:
                result["description_zh"] = "该执行形状尚无生产Shape适配，不能据此认定尺寸已验证。"
                result["unresolved_fields"] = ["component:" + component]
                return result
            structure = {key: value for key, value in parameters.items() if key in fields}
            result["ignored_parameters"][node.node_id] = sorted(set(parameters) - fields)
            result["task_dimensions"] = dims
            result["report"] = infer_model_shapes(component, structure, dims, mode=mode)
        else:
            result["description_zh"] = "该组合尚无实际固定图Shape适配；不宣称任意DAG支持。"
            result["unresolved_fields"] = ["graph.execution_shape"]
            return result
        report = result["report"]
        if report["valid"]:
            result.update(status="passed", description_zh="已复用设计接口的同一Shape内核解释当前结构和可用尺寸；不是执行许可。")
            if any("hpo" in node.parameters for node in nodes):
                result.update(status="warning", description_zh="仅解释搜索前基础结构；最终候选由搜索决定，不能把基础Shape当选优模型。")
                result["unresolved_fields"] = ["selected_search_candidate"]
        else:
            result["description_zh"] = "当前Shape未能完整解释；请查看原内核错误。静态范围不足不替代原生产准入。"
            result["unresolved_fields"] = [item["field"] for item in report["error_items"]]
    except MissingShapeObservation as exc:
        result["unresolved_fields"] = [str(exc)]
        result["description_zh"] = "本次预检缺少必要尺寸或来源观察，不猜测也不额外读文件：" + str(exc)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        result["description_zh"] = "已有尺寸观察无法安全映射到Shape合同：" + str(exc)
        result["unresolved_fields"] = ["shape.observations"]
    return result
