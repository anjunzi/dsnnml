"""Copy authoritative configuration, never model state, into a fresh order."""

import copy
import hashlib
import json

from dsnnml.service.schemas import ProductionOrderSubmit


def build_retraining_request(source, order, body):
    inherited = {key: copy.deepcopy(order[key]) for key in (
        "recipe_snapshot", "data_bindings", "acceptance_criteria", "delivery_options", "requested_delivery_format",
        "training_control",
    ) if key in order}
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
    snapshot = json.dumps(order, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    provenance = {"kind": "configuration_only", "job_id": source["job_id"],
                  "order_id": order["order_id"], "order_sha256": hashlib.sha256(snapshot).hexdigest(),
                  "removed_parent_settings": removed}
    return request, provenance
