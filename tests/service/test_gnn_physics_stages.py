"""Internal constrained fixed-POD stages; public admission remains closed."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.models.reduction import PODReducer
from dsnnml.service import gnn_candidate_stages as stages
from tests.service.test_gnn_candidate_stages import decoder_context, gnn_stage, pod_stage
from tests.service.test_gnn_physics_parent import physics_parent


@pytest.mark.parametrize("device,aggregator", [("cpu", "sage"), ("cpu", "gat"), ("cuda:0", "sage"), ("cuda:0", "gat")])
def test_internal_physics_stages_preserve_rules_pod_and_deliver_onnx(tmp_path, monkeypatch, device, aggregator):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parent, recipe, ref, payload, *_ = physics_parent(tmp_path, aggregator)
    before = {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    monkeypatch.setattr(PODReducer, "fit", lambda *a, **kw: pytest.fail("candidate refitted POD"))
    pod = pod_stage(tmp_path, recipe, ref, device=device)
    trained = gnn_stage(tmp_path, recipe, ref, pod, device=device)
    native = torch.load(trained.artifacts["native_snapshot"], map_location="cpu", weights_only=True)
    checkpoint = torch.load(trained.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    assert native["physics_contract"] == checkpoint["physics_contract"] == payload["physics_contract"]
    assert checkpoint["incremental"]["physics_contract"] == payload["physics_contract"]
    assert all("phys_residual" in row and "train_total_loss" in row for row in checkpoint["history"])
    for key, value in payload["pod"]["state_dict"].items():
        assert torch.equal(value, native["pod"]["state_dict"][key])
    # Decoder is independently allowed to run on CPU; native weights are portable.
    decoded = stages.execute_candidate_decoder(decoder_context(tmp_path, recipe, ref, trained))
    summary = decoded.outputs["summary"]
    assert summary["physics_contract"] == payload["physics_contract"]
    assert summary["incremental"]["auto_publish"] is False
    assert set(summary["conservation_residual"]) == {"mass_residual", "momentum_residual"}
    assert all(np.isfinite(value) and value >= 0 for value in summary["conservation_residual"].values())
    card = json.loads((tmp_path / "candidate/card.json").read_text(encoding="utf-8"))
    assert card["physics"]["physics_contract"] == payload["physics_contract"]
    assert card["training"]["incremental"]["physics_contract"] == payload["physics_contract"]
    session = ort.InferenceSession(Path(decoded.artifacts["onnx_step_model"]).read_bytes(), providers=["CPUExecutionProvider"])
    output = session.run(None, {session.get_inputs()[0].name: np.ones((3, 2), dtype=np.float32)})[0]
    assert output.shape == (3, 12) and np.isfinite(output).all()
    assert before == {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    assert list((tmp_path / "candidate/checkpoints/in_progress").glob("*-resume.json"))


def test_physics_final_epoch_retry_preserves_rules_without_new_updates(tmp_path, monkeypatch):
    _, recipe, ref, parent, *_ = physics_parent(tmp_path)
    pod = pod_stage(tmp_path, recipe, ref)
    save = stages.save_gnn_snapshot
    def fail(*args, **kwargs):
        raise OSError("physics native delivery failed")
    monkeypatch.setattr(stages, "save_gnn_snapshot", fail)
    with pytest.raises(OSError, match="native delivery"):
        gnn_stage(tmp_path, recipe, ref, pod)
    monkeypatch.setattr(stages, "save_gnn_snapshot", save)
    for run, source in (("retry", "candidate"), ("retry-again", "retry")):
        pod = pod_stage(tmp_path, recipe, ref, run=run, source=source)
        trained = gnn_stage(tmp_path, recipe, ref, pod, run=run, source=source)
        checkpoint = torch.load(trained.artifacts["checkpoint"], map_location="cpu", weights_only=True)
        assert checkpoint["resumed_from_epoch"] == 2
        assert checkpoint["physics_contract"] == parent["physics_contract"]
        events = [json.loads(line) for line in (tmp_path / run / "events.jsonl").read_text().splitlines()]
        assert not [event for event in events if event["event"] == "epoch"]
        assert list((tmp_path / run / "checkpoints/in_progress").glob("*-resume.json"))


@pytest.mark.parametrize("problem", ["missing", "changed"])
def test_decoder_refuses_missing_or_changed_physics_stage_evidence(tmp_path, problem):
    _, recipe, ref, *_ = physics_parent(tmp_path)
    trained = gnn_stage(tmp_path, recipe, ref, pod_stage(tmp_path, recipe, ref))
    path = Path(trained.artifacts["checkpoint"])
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if problem == "missing":
        payload.pop("physics_contract")
    else:
        payload["physics_contract"]["lambda_pde"] = .3
    torch.save(payload, path)
    trained.output_artifacts["predicted_coefficients"] = ArtifactRef.from_local_file(
        "changed", path, kind="stage_output", format="application/x-pytorch", version="2.0")
    with pytest.raises(ValueError, match="identity"):
        stages.execute_candidate_decoder(decoder_context(tmp_path, recipe, ref, trained))
    assert not (tmp_path / "candidate/onnx/blackbox_step.onnx").exists()
