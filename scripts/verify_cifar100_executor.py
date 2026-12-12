"""Qualify the independent CPU executor without enabling production HTTP."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.image_execution import COMPONENT, build_image_worker_registry
from dsnnml.service.node_execution_backend import NodeProcessExecutionBackend
from dsnnml.service.node_runner import (
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeRuntimeResources,
)
from dsnnml.service.node_worker import NodeProcessExecutor


def verify(data, workspace):
    from jsonschema import Draft202012Validator

    raw = json.loads((data.parent / "benchmark_manifest.json").read_bytes())
    if raw["source_split"] != "official_train" or raw["official_test_used"] is not False:
        raise ValueError("executor acceptance requires the official train-only benchmark subset manifest")
    digest = "sha256:" + raw["sha256"]
    data = data.resolve(strict=True)
    source = ArtifactRef("cifar100-official-train-1000-v1", data.as_uri(), "dataset", "npz", digest,
                         "v1-" + raw["sha256"][:16], {"contract_id": "cifar100-train-subset-v1"})
    workspace.mkdir(parents=True, exist_ok=False)
    runtime = NodeRuntimeResources.from_local_workspace(workspace.name, workspace,
                                                        metadata={"image_initialization_policy": "fresh"})
    request = NodeExecutionRequest("cifar100-executor-v1", NodeExecutionEnvelope(
        graph_id="cifar100-classifier-v1", component=COMPONENT, node_id="image", stage_id="stage-1",
        input_ports=("training_data",), output_ports=("predictions",), inputs={"training_data": source},
        parameters={"epochs": 1}, execution_fingerprint=raw["sha256"],
    ), runtime)
    result = NodeProcessExecutionBackend(
        build_image_worker_registry, executor_factory=partial(NodeProcessExecutor, timeout_seconds=120),
    ).execute(request)
    card = json.loads(Path(result.artifacts["base_card"]).read_bytes())
    schema_path = Path(__file__).resolve().parents[1] / "contracts/image-classifier-model-card-v1.schema.json"
    schema = json.loads(schema_path.read_bytes())
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(card)
    rows = card["evaluation"]["by_class"]
    summary = card["evaluation"]["metrics"]
    assert [r["class_id"] for r in rows] == list(range(100))
    assert all(r["top1_correct"] <= r["top5_correct"] <= r["support"] for r in rows)
    assert card["inference"]["output"]["class_id_order"] == list(range(100))
    assert summary == result.metrics == dict(rows=sum(r["support"] for r in rows),
        top1=sum(r["top1_correct"] for r in rows) / 100, top5=sum(r["top5_correct"] for r in rows) / 100)
    assert card["dataset"]["checksum"] == "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest() == digest
    model = Path(result.artifacts["model"])
    assert model.stat().st_size == card["model"]["size_bytes"]
    assert "sha256:" + hashlib.sha256(model.read_bytes()).hexdigest() == card["model"]["checksum"]
    assert result.output_artifacts["predictions"].checksum == card["model"]["checksum"]
    assert not list(workspace.rglob("*.pt"))
    report = dict(status="passed", worker="node_process", accuracy_gate=False, production_http_registered=False,
                  epochs=card["training"]["epochs"], best_epoch=card["training"]["best_epoch"],
                  dataset_sha256=digest, metrics=summary, parity_batches=card["inference"]["verified_batches"],
                  model_sha256=card["model"]["checksum"], official_test_used=False)
    with (workspace / "executor_acceptance.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.workspace), indent=2))


if __name__ == "__main__":
    main()
