"""Offline simulated SAC as an isolated API training node."""

import json

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import NodeExecutionResult


def execute_sac(context):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    from dsnnml.service.cnn_execution import _publish, _staging_directory
    from dsnnml.training.sac_offline import fit_sac, load_control_environment

    if context.component != "SACAgent" or context.runtime is None or set(context.inputs) != {"environment"}:
        raise ValueError("SAC requires the controlled environment port")
    source = context.inputs["environment"]
    if source.format not in {"npz", "application/x-npz"} or not source.checksum:
        raise ValueError("SAC environment requires checksum-pinned NPZ")
    if source.metadata.get("contract_id", "offline-control-v1") != "offline-control-v1":
        raise ValueError("invalid SAC environment contract")
    def check(point):
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested(point)
    check("sac_start")
    environment = load_control_environment(source.local_path())
    policy, report = fit_sac(environment, context.parameters, device=context.runtime.device, check=check)
    root = context.runtime.local_workspace()
    target = root / "onnx/blackbox_step.onnx"
    base_card = root / "sac/card.json"
    summary = {"mean_return": report["test"]["mean_return"], "safety_stops": report["test"]["safety_stops"],
        "delivery_type": "offline_simulation_policy", "onnx_step_model": str(target), **report}
    card = {"schema_version": "1.0", "job_id": context.runtime.run_id, "subject_id": context.runtime.run_id,
        "subject_name": "Offline simulated control policy", "architecture": "SAC-deterministic-actor",
        "framework": "PyTorch " + torch.__version__, "num_params": sum(v.numel() for v in policy.parameters()),
        "input_variables": ["state_" + str(i) for i in range(environment["A"].shape[0])],
        "output_variables": ["action_" + str(i) for i in range(environment["B"].shape[1])],
        "normalization": {"applied": False}, "training": report,
        "evaluation": {"source": "test_initial_states_only", "summary": report["test"]},
        "physics": {"enabled": False}, "artifacts": {"onnx_step_model": str(target)},
        "extra": {"synthetic_environment_only": True, "action_bounds": [-1, 1],
                  "reward": "-sum(state**2)-0.05*sum(action**2)", "state_safety_abs_limit": 10,
                  "horizon_is_truncation": True, "auto_publish": False}}
    with _staging_directory(root) as staging:
        check("sac_before_export")
        model = staging / "model.onnx"
        torch.onnx.export(policy, torch.zeros(1, environment["A"].shape[0]), str(model), opset_version=17,
            input_names=["state"], output_names=["action"], dynamic_axes={"state": {0: "batch"}, "action": {0: "batch"}})
        onnx.checker.check_model(onnx.load(str(model)))
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        test = environment["test_initial_states"]
        actual = session.run(None, {"state": test})[0]
        with torch.no_grad():
            np.testing.assert_allclose(actual, policy(torch.from_numpy(test)).numpy(), rtol=1e-4, atol=1e-6)
        for name, value in (("card.json", card), ("root_card.json", card), ("report.json", report)):
            (staging / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        torch.save({"schema": "sac-policy-v1", "state_dict": policy.state_dict(), "report": report}, staging / "policy.pt")
        check("sac_before_publish")
        _publish([(model, target), (staging / "card.json", base_card), (staging / "root_card.json", root / "card.json"),
                  (staging / "report.json", root / "sac/report.json"), (staging / "policy.pt", root / "sac/policy.pt")], context)
    return NodeExecutionResult(metrics=report["test"], artifacts={"model": str(target), "base_card": str(base_card),
        "checkpoint": str(root / "sac/policy.pt")}, outputs={"summary": summary},
        output_artifacts={"policy": ArtifactRef.from_local_file(context.runtime.run_id + ":policy", target, kind="model", format="onnx")})
