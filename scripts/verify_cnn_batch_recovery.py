"""Synthetic hard-exit recovery plus real HTTP delivery; never production acceptance."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def child(directory, phase, device):
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.cnn_execution import execute_cnn_field
    from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
    from dsnnml.training.resume_checkpoint import RunCheckpointStore

    request = json.loads((directory / "data/production_order.local.json").read_text(encoding="utf-8"))
    workspace = directory / phase
    workspace.mkdir(exist_ok=False)
    if phase == "interrupted":
        original = RunCheckpointStore.save

        def exit_after_commit(self, payload, **kwargs):
            result = original(self, payload, **kwargs)
            if kwargs.get("completed_batches") == 1 and kwargs["completed_epoch"] == 0:
                os._exit(73)  # Intentional child-only hard exit, without Python cleanup.
            return result

        RunCheckpointStore.save = exit_after_commit
    context = NodeExecutionContext(component="CNNFieldEncoder", node_id="cnn", stage_id="train",
        execution_fingerprint="b" * 64,
        inputs={"training_data": ArtifactRef.from_value(request["data_bindings"]["cnn.training_data"])},
        payload={"parameters": request["recipe_snapshot"]["nodes"][0]["parameters"]},
        runtime=NodeRuntimeResources.from_local_workspace(phase, workspace, device=device,
            metadata={"resume_source_run_id": "interrupted"} if phase == "resumed" else {}))
    result = execute_cnn_field(context)
    (workspace / "result.json").write_text(json.dumps({"artifacts": result.artifacts, "summary": result.outputs["summary"]}), encoding="utf-8")


def verify(directory, device):
    import torch

    from scripts.generate_minimal_cnn_dataset import generate
    from scripts.verify_minimal_cnn_dataset import verify as verify_http

    directory.mkdir(parents=True, exist_ok=False)
    report = {"status": "failed", "device": device, "synthetic": True, "production_approved": False}
    try:
        generate(directory / "data", checkpoint_interval_batches=1)
        for phase in ("baseline", "interrupted", "resumed"):
            completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--output-dir", str(directory),
                "--device", device, "--child", phase], cwd=str(ROOT), capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=120)
            (directory / (phase + ".log")).write_text(completed.stdout + completed.stderr, encoding="utf-8")
            expected_code = 73 if phase == "interrupted" else 0
            if completed.returncode != expected_code:
                raise RuntimeError(f"{phase}: exit {completed.returncode}, expected {expected_code}; see {phase}.log")
        baseline, resumed = [json.loads((directory / name / "result.json").read_text(encoding="utf-8"))
                             for name in ("baseline", "resumed")]
        if resumed["summary"]["resumed_from_batch"] != 1 or resumed["summary"]["resume_source_job_id"] != "interrupted":
            raise AssertionError("hard-exit checkpoint was not restored")
        states = [torch.load(result["artifacts"]["checkpoint"], map_location="cpu", weights_only=True)
                  for result in (baseline, resumed)]
        for name, value in states[0]["state_dict"].items():
            if not torch.equal(value, states[1]["state_dict"][name]):
                raise AssertionError("weight mismatch: " + name)
        cards = [json.loads(Path(result["artifacts"]["base_card"]).read_text(encoding="utf-8"))
                 for result in (baseline, resumed)]
        if cards[0]["training"]["history"] != cards[1]["training"]["history"]:
            raise AssertionError("training history mismatch")
        if Path(baseline["artifacts"]["model"]).read_bytes() != Path(resumed["artifacts"]["model"]).read_bytes():
            raise AssertionError("ONNX bytes mismatch")
        report["hard_exit_recovery"] = {"exit_code": 73, "resumed_from_epoch": 0, "resumed_from_batch": 1,
                                         "weights_history_onnx_equal": True}
        report["http"] = verify_http(directory / "data/production_order.local.json", directory / "http-jobs",
                                      120, device, transport="http")
        report["status"] = "succeeded"
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--child", choices=("baseline", "interrupted", "resumed"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args.output_dir.resolve(), args.child, args.device)
        return 0
    report = verify(args.output_dir.resolve(), args.device)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
