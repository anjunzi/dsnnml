"""Copy authoritative configuration, never model state, into a fresh order."""

import copy
import hashlib
import json

from dsnnml.service.schemas import ProductionOrderSubmit


def build_retraining_request(source, order, body, *, s3_inputs=None):
    from dsnnml.domain.image_classification import is_image_order

    if "s3_input_binding" in order:
        from dsnnml.service.s3_production_inputs import verify_s3_order

        verify_s3_order(order, device=source.get("device", "cpu"), config=s3_inputs)
        if body.model_fields_set & {"data_bindings", "recipe_snapshot", "device", "training_control"}:
            raise ValueError("S3 retraining preserves the approved recipe, data and source device")
    inherited = {key: copy.deepcopy(order[key]) for key in (
        "recipe_snapshot", "data_bindings", "acceptance_criteria", "delivery_options", "requested_delivery_format",
        "training_control", "publication_required",
    ) if key in order}
    if "s3_input_binding" in order:
        from dsnnml.service.s3_production_inputs import source_data_bindings

        inherited["data_bindings"] = source_data_bindings(order)
    supplied = body.model_dump(mode="json", exclude_unset=True)
    removed = []
    if "recipe_snapshot" not in supplied:
        for node in inherited["recipe_snapshot"]["nodes"]:
            parameters = node.get("parameters", {})
            if node["component"] in {"CNNFieldEncoder", "LSTMBlackbox", "TransformerAnomalyDetector", "GNNTopologyModel", "FieldSurrogate", "JointTemporalField"} and "incremental" in parameters:
                del parameters["incremental"]
                removed.append(node["node_id"] + ".incremental")
                if node["component"] == "FieldSurrogate" and "seed" in parameters:
                    del parameters["seed"]
                    removed.append(node["node_id"] + ".seed")
                if node["component"] == "GNNTopologyModel":
                    for key in ("batch_size", "seed", "checkpoint_interval_batches"):
                        if key in parameters:
                            del parameters[key]
                            removed.append(node["node_id"] + "." + key)
    inherited.update(name="重新训练：" + str(order["name"]), device=source.get("device", "cpu"), created_by="")
    inherited.update(supplied)
    inherited["initialization_policy"] = "fresh"
    request = ProductionOrderSubmit(**inherited)
    nodes = request.recipe_snapshot.get("nodes")
    if not isinstance(nodes, list) or not nodes or not all(isinstance(node, dict) for node in nodes):
        raise ValueError("retraining requires a non-empty list of recipe nodes")
    if is_image_order(order) != is_image_order({"recipe_snapshot": request.recipe_snapshot}):
        raise ValueError("image retraining cannot change the execution family")
    snapshot = json.dumps(order, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    provenance = {"kind": "configuration_only", "job_id": source["job_id"],
                  "order_id": order["order_id"], "order_sha256": hashlib.sha256(snapshot).hexdigest(),
                  "removed_parent_settings": removed}
    return request, provenance
