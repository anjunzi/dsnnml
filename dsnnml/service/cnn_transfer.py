"""Shared read-only transfer preparation for preview and actual installation."""

from types import SimpleNamespace

from dsnnml.domain.cnn_transfer import cnn_architecture, validate_cnn_transfer
from dsnnml.domain.cnn_update import cnn_update_modules


def verify_cnn_transfer_parent(parent, spec, payload):
    """Recheck the service order, including non-HPO admission, on every execution."""
    from dsnnml.service.candidate_parent import inspect_candidate_parent
    from dsnnml.service.cnn_execution import _parameters

    if not isinstance(payload, dict) or not isinstance(payload.get("parameters"), dict):
        raise ValueError("invalid CNN transfer parent snapshot")
    order, hashes = inspect_candidate_parent({"job_id": spec["parent_job_id"], "status": "succeeded"},
        parent / "order.json", parent / "onnx/blackbox_step.onnx")
    if any(hashes[name] != spec[name] for name in hashes):
        raise ValueError("CNN transfer parent changed during verification")
    nodes = order["recipe_snapshot"]["nodes"]
    if len(nodes) != 1 or nodes[0]["component"] != "CNNFieldEncoder":
        raise ValueError("CNN transfer requires an independent CNN parent")
    expected = _parameters(SimpleNamespace(parameters=nodes[0]["parameters"]))
    actual = payload.get("parameters", {})
    fields = ("input_variables", "output_variables", "grid_length", "grid_depth", "grid_height", "grid_width", "component_definition")
    if any(expected.get(name) != actual.get(name) for name in fields) or cnn_architecture(expected) != cnn_architecture(actual):
        raise ValueError("CNN transfer parent order and snapshot architecture disagree")


def prepare_cnn_transfer(payload, parameters, model, dataset_sha256):
    """Return normalization, per-key evidence and mapping; never mutate a model/RNG.

    The caller must verify the native file identity before invoking this function.
    Every parent tensor is checked, including explicitly unused tensors.
    """
    import torch

    from dsnnml.models.cnn_designed import build_cnn_model
    from dsnnml.service.cnn_execution import _parameters
    from dsnnml.service.cnn_incremental import validate_parent_snapshot
    from dsnnml.training.cnn_update import cnn_update_plan

    if not isinstance(payload, dict) or not isinstance(payload.get("parameters"), dict):
        raise ValueError("invalid CNN transfer parent snapshot")
    source = _parameters(SimpleNamespace(parameters=payload["parameters"]))
    spec = validate_cnn_transfer(parameters["incremental"]["transfer"], parameters, source)
    with torch.device("meta"):
        parent = build_cnn_model(source)
    normalization = validate_parent_snapshot(payload, source, parent.state_dict(), dataset_sha256)

    def keys(network, config, module_id):
        roots = cnn_update_modules(config)[module_id]
        result = []
        for root in roots:
            for relative, layer in network.get_submodule(root).named_modules():
                prefix = root + ("." + relative if relative else "")
                for name, _ in list(layer.named_parameters(recurse=False)) + list(layer.named_buffers(recurse=False)):
                    result.append((prefix + "." + name, type(layer).__name__, name))
        return result

    parent_state, target_state = payload["state_dict"], model.state_dict()
    source_for_target = {}
    for item in spec["module_mapping"]:
        left, right = keys(parent, source, item["source"]), keys(model, parameters, item["target"])
        if not left or len(left) != len(right):
            raise ValueError("CNN transfer module state cardinality mismatch")
        for (src, src_type, src_role), (dst, dst_type, dst_role) in zip(left, right):
            if ((src_type, src_role) != (dst_type, dst_role)
                    or parent_state[src].shape != target_state[dst].shape
                    or parent_state[src].dtype != target_state[dst].dtype):
                raise ValueError("CNN transfer tensor type, role or shape mismatch")
            source_for_target[dst] = src
    plan = cnn_update_plan(model, parameters)
    updated = set(plan["updated_buffer_names"])
    parameter_names = set(dict(model.named_parameters()))
    records = []
    for name, tensor in target_state.items():
        src = source_for_target.get(name)
        reset = src is not None and name.endswith("num_batches_tracked") and name in updated
        records.append({"target_key": name, "source_key": src, "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                        "action": "reset_batch_counter" if reset else "inherit" if src is not None else "initialize",
                        "state_kind": "parameter" if name in parameter_names else "buffer"})
    report = {"schema_version": "1.0", "contract": spec["contract"], "module_mapping": spec["module_mapping"],
              "source_architecture": cnn_architecture(source),
              "source_definition_sha256": source.get("component_definition", {}).get("definition_sha256"),
              "target_definition_sha256": parameters["component_definition"]["definition_sha256"],
              "parent_checkpoint_sha256": parameters["incremental"]["checkpoint_sha256"],
              "initialization": spec["initialization"], "initialization_seed": parameters["seed"],
              "target_state": records, "unused_source_keys": [key for key in parent_state if key not in source_for_target.values()],
              "function_equivalence_verified": False,
              "description_zh": "仅验证显式局部结构/张量兼容，不证明换位置后的语义等价、精度或收益；未映射项明确初始化，父模型不变。"}
    return normalization, report, source_for_target
