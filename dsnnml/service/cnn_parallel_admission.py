"""Submission-time scope restrictions for explicit parallel CNN search."""


def validate_parallel_order(order, device):
    nodes = (order or {}).get("recipe_snapshot", {}).get("nodes", [])
    parallel = [node for node in nodes
        if isinstance(node.get("parameters", {}).get("hpo"), dict)
        and node["parameters"]["hpo"].get("workers", 1) == 2]
    if not parallel:
        return
    if (len(nodes) != 1 or parallel[0].get("component") != "CNNFieldEncoder"
            or device != "cpu" or order.get("requested_delivery_format") != "onnx"):
        raise ValueError("parallel CNN HPO requires a standalone CNN, explicit cpu and onnx delivery")
