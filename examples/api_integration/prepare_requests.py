"""Prepare portable CNN integration requests; never submit, train or alter input data."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build_requests(data_path=None, service_data_uri=None):
    sample = ROOT / "sample_data" / "minimal_cnn_field"
    data = Path(data_path or sample / "cnn_grids_minimal.npz").resolve(strict=True)
    order = json.loads((sample / "production_order.local.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    artifact = order["data_bindings"]["cnn.training_data"]
    artifact["uri"] = service_data_uri or data.as_uri()
    artifact["checksum"] = "sha256:" + digest
    order["initialization_policy"] = "fresh"
    order["idempotency_key"] = "integration-cnn-" + digest[:24]
    graph = order["recipe_snapshot"]
    multi = copy.deepcopy(order)
    multi.update(order_id="integration-multi-" + digest[:24],
                 idempotency_key="integration-multi-" + digest[:24], name="最小双目标CNN TPE示例")
    multi["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=1, hpo={
        "sampler": "tpe", "search_space": {"kernel_size": [1, 3]},
        "max_trials": 2, "timeout_seconds": 120, "seed": 7, "startup_trials": 1,
        "max_suggestions": 16, "max_reserved_epochs": 4,
        "multi_objective": {"objectives": ["validation_standardized_mse", "trainable_parameter_count"],
                            "selection": {"strategy": "lexicographic",
                                          "priority": ["validation_standardized_mse", "trainable_parameter_count"]}},
    })
    definition = json.loads((ROOT / "contracts/examples/cnn-component-definition.json").read_text(encoding="utf-8"))
    return {
        "component-definition-validation.json": {"definition": definition},
        "production-order.json": order,
        "tpe-multi-order.json": multi,
        "graph-validation.json": {"graph": graph},
        "dataset-validation.json": {"contract_id": "grid-supervised-v1", "artifact": artifact,
                                    "parameters": graph["nodes"][0]["parameters"]},
        "retry.json": {"idempotency_key": "integration-retry-001", "reason": "显式失败重试"},
        "cancel.json": {"reason": "用户停止本次测试"},
        "retrain.json": {"name": "独立重新训练", "idempotency_key": "integration-retrain-001"},
        "coupling-redistribute.json": {"flows": [1.0, 1.0], "target_total": 3.0,
                                      "ratios": [1.0, 1.0], "mass_tol": 0.001},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--service-data-uri")
    args = parser.parse_args()
    payloads = build_requests(args.data, args.service_data_uri)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, body in payloads.items():
        (args.output_dir / name).write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(payloads)} requests; no HTTP request or training executed. Reuse keys only for identical requests.")


if __name__ == "__main__":
    main()
