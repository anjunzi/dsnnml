"""Static, dependency-free contract for the fixed image classifier."""

import math

COMPONENT = "ResNet18ImageClassifier"
SHAPE = "image_classification_v1"
DATA_CONTRACT = "cifar100-train-subset-v1"
PARAMETERS = {"epochs": (1, 6, 1), "batch_size": (4, 64, 32), "lr": (1e-5, .1, .01),
              "seed": (0, 2**31 - 1, 31)}


def image_training_parameters(raw):
    if set(raw) - PARAMETERS.keys():
        raise ValueError("unsupported image training parameters")
    result = {name: raw.get(name, default) for name, (_, _, default) in PARAMETERS.items()}
    for name, (lo, hi, _) in PARAMETERS.items():
        value = result[name]
        permitted = type(value) in (int, float) if name == "lr" else type(value) is int
        if not permitted or not lo <= value <= hi or (name == "lr" and not math.isfinite(value)):
            raise ValueError(f"image {name} is outside the allowed type or range [{lo}, {hi}]")
    result["lr"] = float(result["lr"])
    return result


def is_image_order(order):
    return any(n.get("component") == COMPONENT for n in (order or {}).get("recipe_snapshot", {}).get("nodes", []))
