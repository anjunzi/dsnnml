"""Offline simulated SAC as an isolated API training node."""
import json

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.export.torchscript import torchscript_export
from dsnnml.service.node_runner import NodeExecutionResult


def execute_sac(context):
    import onnx  # noqa: F401 -- Windows native import order before training imports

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
    semantics = None
    if "control_semantics" in source.metadata:
        from dsnnml.domain.sac_semantics import validate_control_semantics

        semantics = validate_control_semantics(source.metadata["control_semantics"],
                                               environment["A"].shape[0], environment["B"].shape[1])
    selected_weights = []
    if "component_definition" in context.parameters or context.runtime.metadata.get("sac_training_id"):
        from dsnnml.service.sac_training import train_sac

        if not context.runtime.metadata.get("sac_training_id"):
            raise ValueError("custom SAC requires service-owned training identity")
        policy, report = train_sac(context, environment, check,
            on_selected_weights=selected_weights.append)
    else:
        policy, report = fit_sac(environment, context.parameters, device=context.runtime.device, check=check)
    if semantics is not None:
        report["control_semantics"] = semantics
    return publish_sac_result(context, environment, policy, report, selected_weights, check)


def publish_sac_result(context, environment, policy, report, selected_weights, check, *, assessment=None):
    """Shared validated delivery; caller authenticates its execution/lineage."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    from dsnnml.service.cnn_execution import _publish, _staging_directory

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
    definition = report.get("component_definition")
    owned_weights = (definition is not None or bool(context.runtime.metadata.get("sac_training_id"))
                     or "candidate_initialization" in report)
    if definition is not None:
        card["component_definition"] = definition
    with _staging_directory(root) as staging:
        check("sac_before_export")
        model = staging / "model.onnx"
        torchscript_export(policy, torch.zeros(1, environment["A"].shape[0]), str(model), opset_version=17, dynamo=False,
            input_names=["state"], output_names=["action"], dynamic_axes={"state": {0: "batch"}, "action": {0: "batch"}})
        onnx.checker.check_model(onnx.load(str(model)))
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        test = environment["test_initial_states"]
        actual = session.run(None, {"state": test})[0]
        with torch.no_grad():
            np.testing.assert_allclose(actual, policy(torch.from_numpy(test)).numpy(), rtol=1e-4, atol=1e-6)
        if assessment is not None:
            paired = assessment(model.read_bytes())
            report["paired_assessment"] = paired
            summary["paired_assessment"] = paired
            card["evaluation"]["paired_assessment"] = paired
        for name, value in (("card.json", card), ("root_card.json", card), ("report.json", report)):
            (staging / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        snapshot = {"schema": "sac-policy-v1", "state_dict": policy.state_dict(), "report": report}
        if definition is not None:
            snapshot.update(schema="sac-designed-policy-v1", component_definition=definition,
                            state_dim=environment["A"].shape[0], action_dim=environment["B"].shape[1])
        torch.save(snapshot, staging / "policy.pt")
        extra_publications = []
        if owned_weights:
            if len(selected_weights) != 1:
                raise ValueError("owned SAC delivery requires selected network weights")
            torch.save(selected_weights[0], staging / "selected_weights.pt")
            extra_publications.append((staging / "selected_weights.pt", root / "sac/selected_weights.pt"))
        check("sac_before_publish")
        _publish([(model, target), (staging / "card.json", base_card), (staging / "root_card.json", root / "card.json"),
                  (staging / "report.json", root / "sac/report.json"), (staging / "policy.pt", root / "sac/policy.pt")]
                 + extra_publications, context)
    extra_artifacts = {"selected_weights": str(root / "sac/selected_weights.pt")} if owned_weights else {}
    return NodeExecutionResult(metrics=report["test"], artifacts={"model": str(target), "base_card": str(base_card),
        "checkpoint": str(root / "sac/policy.pt"), **extra_artifacts}, outputs={"summary": summary},
        output_artifacts={"policy": ArtifactRef.from_local_file(context.runtime.run_id + ":policy", target, kind="model", format="onnx")})
