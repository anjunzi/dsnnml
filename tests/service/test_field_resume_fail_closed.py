"""Ordinary fixed-field recovery cannot fall back to a fresh fit."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.models.field_surrogate import FieldSurrogate
from dsnnml.service.field_surrogate_execution import execute_field_surrogate
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_field_surrogate_cancellation import _CancelAt, _context, _dataset


def _resume_context(root, data, source):
    context = _context(root, data, epochs=2)
    return replace(context, runtime=replace(context.runtime,
        metadata={**context.runtime.metadata, "resume_source_run_id": source}))


def test_missing_checkpoint_in_explicit_source_is_not_a_fresh_training_request(tmp_path):
    data = _dataset(tmp_path / "data.npz")
    (tmp_path / "missing").mkdir()  # Directory exists, but no usable checkpoint.
    context = _resume_context(tmp_path / "retry", data, "missing")
    with pytest.raises(ValueError, match="FieldSurrogate resume"):
        execute_field_surrogate(context)
    assert not (tmp_path / "retry/card.json").exists()
    assert not (tmp_path / "retry/events.jsonl").exists()


def test_changed_assembly_cannot_mix_old_weights_with_new_fit_report(tmp_path, monkeypatch):
    data = _dataset(tmp_path / "data.npz")
    source = _context(tmp_path / "source", data, epochs=2,
                      token=_CancelAt("field_surrogate_epoch_complete"))
    with pytest.raises(CancellationRequested):
        execute_field_surrogate(source)
    before = {p.relative_to(tmp_path / "source"): p.read_bytes()
              for p in (tmp_path / "source").rglob("*") if p.is_file()}
    assemble = FieldSurrogate.assemble

    def changed(*args, **kwargs):
        model, report = assemble(*args, **kwargs)
        model.rbf.c *= 2
        return model, report._replace(rbf_loocv_error=report.rbf_loocv_error + 1.)

    monkeypatch.setattr(FieldSurrogate, "assemble", changed)
    with pytest.raises(ValueError, match="FieldSurrogate resume"):
        execute_field_surrogate(_resume_context(tmp_path / "retry", data, "source"))
    assert not (tmp_path / "retry/events.jsonl").exists()
    assert before == {p.relative_to(tmp_path / "source"): p.read_bytes()
                      for p in (tmp_path / "source").rglob("*") if p.is_file()}


def _stopped_source(root, data):
    context = _context(root, data, epochs=2,
                       token=_CancelAt("field_surrogate_epoch_complete"))
    with pytest.raises(CancellationRequested):
        execute_field_surrogate(context)
    return RunCheckpointStore(root / "checkpoints/in_progress",
        component=context.component, node_id=context.node_id,
        execution_fingerprint=context.execution_fingerprint)


@pytest.mark.parametrize("state_key", ["model_state_dict", "best_state_dict"])
@pytest.mark.parametrize("fault", ["nan", "infinity", "dtype", "shape", "missing", "extra", "sparse"])
def test_invalid_model_weights_are_rejected_before_resuming_an_epoch(tmp_path, state_key, fault):
    data = _dataset(tmp_path / "data.npz")
    store = _stopped_source(tmp_path / "source", data)
    payload, status = store.load(store.root)
    assert status == "restored"
    state = payload[state_key]
    name = next(name for name in state if name.endswith("weight_ih_l0"))
    if fault in {"nan", "infinity"}:
        state[name].flatten()[0] = float("nan" if fault == "nan" else "inf")
    elif fault == "dtype":
        state[name] = state[name].double()
    elif fault == "shape":
        state[name] = state[name].flatten()
    elif fault == "missing":
        del state[name]
    elif fault == "extra":
        state["unexpected"] = torch.zeros(1)
    else:
        state[name] = state[name].to_sparse()
    store.save(payload, completed_epoch=1)
    before = {p.relative_to(tmp_path / "source"): p.read_bytes()
              for p in (tmp_path / "source").rglob("*") if p.is_file()}
    # This public cancellation boundary limits the OLD implementation too:
    # a missed rejection cannot update another batch or export a bad model.
    context = replace(_resume_context(tmp_path / "retry", data, "source"),
                      cancellation_token=_CancelAt("field_surrogate_epoch"))
    with pytest.raises(ValueError, match="FieldSurrogate resume rejected"):
        execute_field_surrogate(context)
    assert not (tmp_path / "retry/events.jsonl").exists()
    assert before == {p.relative_to(tmp_path / "source"): p.read_bytes()
                      for p in (tmp_path / "source").rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["legacy", "epoch", "optimizer", "rng", "model", "best"])
def test_invalid_state_is_rejected_without_training_or_source_changes(tmp_path, fault):
    data = _dataset(tmp_path / "data.npz")
    store = _stopped_source(tmp_path / "source", data)
    payload, status = store.load(store.root)
    assert status == "restored"
    if fault == "legacy":
        del payload["assembly_sha256"]
    elif fault == "epoch":
        payload["total_epochs"] = 3
    elif fault == "optimizer":
        payload["optimizer_state_dict"] = {}
    elif fault == "rng":
        payload["torch_rng_state"] = "invalid"
    else:
        key = "model_state_dict" if fault == "model" else "best_state_dict"
        payload[key]["lstm.input_mean"] = payload[key]["lstm.input_mean"] + 1
    # Re-sign a synthetic generation to exercise semantic checks, not size/hash rejection.
    store.save(payload, completed_epoch=1)
    before = {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="FieldSurrogate resume rejected"):
        execute_field_surrogate(_resume_context(tmp_path / "retry", data, "source"))
    assert not (tmp_path / "retry/events.jsonl").exists()
    assert before == {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}


@pytest.mark.parametrize("fault", ["best_epoch", "best_val", "history_epoch", "history_loss",
                                   "history_lr", "history_extra", "total_float", "best_weight"])
def test_inconsistent_selection_is_rejected_before_resuming_an_epoch(tmp_path, fault):
    data = _dataset(tmp_path / "data.npz")
    store = _stopped_source(tmp_path / "source", data)
    payload, status = store.load(store.root)
    assert status == "restored"
    if fault == "best_epoch":
        payload["best_epoch"] = True
    elif fault == "best_val":
        payload["best_val_loss"] += 1.0
    elif fault == "history_epoch":
        payload["history"][0]["epoch"] = 2
    elif fault == "history_loss":
        payload["history"][0]["train_loss"] = float("nan")
    elif fault == "history_lr":
        payload["history"][0]["lr"] *= 2
    elif fault == "history_extra":
        payload["history"][0]["unknown"] = 1
    elif fault == "total_float":
        payload["total_epochs"] = 2.0
    else:
        state = payload["best_state_dict"]
        name = next(name for name in state if name.endswith("weight_ih_l0"))
        state[name] = state[name] + 1
    store.save(payload, completed_epoch=1)
    before = {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}
    context = replace(_resume_context(tmp_path / "retry", data, "source"),
                      cancellation_token=_CancelAt("field_surrogate_epoch"))
    with pytest.raises(ValueError, match="FieldSurrogate resume rejected"):
        execute_field_surrogate(context)
    assert not (tmp_path / "retry/events.jsonl").exists()
    assert before == {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}


@pytest.mark.parametrize("fault", ["lr", "weight_decay", "params", "missing_state", "extra_state",
                                   "step", "step_type", "first_nan", "second_negative",
                                   "moment_dtype", "moment_shape", "moment_extra"])
def test_invalid_adamw_is_rejected_before_resuming_an_epoch(tmp_path, fault):
    data = _dataset(tmp_path / "data.npz")
    store = _stopped_source(tmp_path / "source", data)
    payload, status = store.load(store.root)
    assert status == "restored"
    saved = payload["optimizer_state_dict"]
    group = saved["param_groups"][0]
    identifier = group["params"][0]
    state = saved["state"][identifier]
    if fault in {"lr", "weight_decay"}:
        group[fault] *= 2
    elif fault == "params":
        group["params"].reverse()
    elif fault == "missing_state":
        del saved["state"][identifier]
    elif fault == "extra_state":
        saved["state"][999] = state
    elif fault == "step":
        state["step"] += 1
    elif fault == "step_type":
        state["step"] = int(state["step"].item())
    elif fault == "first_nan":
        state["exp_avg"].flatten()[0] = float("nan")
    elif fault == "second_negative":
        state["exp_avg_sq"].flatten()[0] = -1
    elif fault == "moment_dtype":
        state["exp_avg"] = state["exp_avg"].double()
    elif fault == "moment_shape":
        state["exp_avg"] = state["exp_avg"].flatten()
    else:
        state["ignored"] = torch.zeros(1)
    store.save(payload, completed_epoch=1)
    before = {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}
    context = replace(_resume_context(tmp_path / "retry", data, "source"),
                      cancellation_token=_CancelAt("field_surrogate_epoch"))
    with pytest.raises(ValueError, match="FieldSurrogate resume rejected"):
        execute_field_surrogate(context)
    assert not (tmp_path / "retry/events.jsonl").exists()
    assert before == {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}


@pytest.mark.parametrize("fault", ["cpu_cuda", "loader_dtype", "loader_shape", "torch_dtype", "torch_shape"])
def test_invalid_random_state_is_rejected_before_resuming_an_epoch(tmp_path, fault):
    data = _dataset(tmp_path / "data.npz")
    store = _stopped_source(tmp_path / "source", data)
    payload, status = store.load(store.root)
    assert status == "restored"
    if fault == "cpu_cuda":
        payload["cuda_rng_states"] = [payload["torch_rng_state"].clone()]
    else:
        key = "data_loader_generator_state" if fault.startswith("loader") else "torch_rng_state"
        payload[key] = payload[key].long() if fault.endswith("dtype") else payload[key][:5]
    store.save(payload, completed_epoch=1)
    before = {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}
    context = replace(_resume_context(tmp_path / "retry", data, "source"),
                      cancellation_token=_CancelAt("field_surrogate_epoch"))
    with pytest.raises(ValueError, match="FieldSurrogate resume rejected"):
        execute_field_surrogate(context)
    assert not (tmp_path / "retry/events.jsonl").exists()
    assert before == {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}


@pytest.mark.parametrize("completed_batches", [0, 1])
def test_batch_checkpoint_cannot_be_reinterpreted_as_an_ordinary_epoch(tmp_path, completed_batches):
    data = _dataset(tmp_path / "data.npz")
    store = _stopped_source(tmp_path / "source", data)
    payload, status = store.load(store.root)
    assert status == "restored"
    # Manifest and payload agree: this must fail for unsupported semantics,
    # not because the file checksum or metadata pair was left inconsistent.
    store.save(payload, completed_epoch=1, completed_batches=completed_batches)
    before = {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}
    context = replace(_resume_context(tmp_path / "retry", data, "source"),
                      cancellation_token=_CancelAt("field_surrogate_epoch"))
    with pytest.raises(ValueError, match="FieldSurrogate resume rejected"):
        execute_field_surrogate(context)
    assert not (tmp_path / "retry/events.jsonl").exists()
    assert before == {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}


@pytest.mark.parametrize("fault", ["none", "corrupt", "legacy", "weights", "adam", "selection", "random"])
def test_http_retry_uses_only_verified_ordinary_source(tmp_path, fault):
    """Owned HTTP failure -> service restart -> actual spawned retry worker."""
    import json

    import yaml
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from tests.service.test_field_candidate_api import _wait_terminal, files

    data = _dataset(tmp_path / "data.npz")
    recipe = yaml.safe_load((Path(__file__).resolve().parents[2]
                            / "configs/recipes/field_surrogate_pod_lstm_rbf.yaml").read_text(encoding="utf-8"))
    recipe["nodes"][0]["parameters"].update(
        n_modes=2, hidden_dims=[4], seq_len=2, epochs=2, batch_size=4, dropout=0.)
    from tests.service.ordinary_failure_boundary import runner
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=runner('field_epoch'))) as client:
        response = client.post("/production-orders", json={
            "name": "ordinary recovery CPU", "device": "cpu", "recipe_snapshot": recipe,
            "requested_delivery_format": "onnx", "data_bindings": {"surrogate.training_data": {
                "artifact_id": "fields", "uri": str(data), "kind": "dataset", "format": "npz"}},
            "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}})
        assert response.status_code == 202, response.text
        source_id = response.json()["job_id"]
        info = _wait_terminal(client, source_id)
        assert info["status"] == "failed" and "injected ordinary field" in info["error"], info
    source = jobs / source_id
    pointer = next((source / "checkpoints/in_progress").glob('*-resume.json'))
    identity = json.loads(pointer.read_text(encoding='utf-8'))
    store = RunCheckpointStore(source / "checkpoints/in_progress", component=identity['component'],
                               node_id=identity['node_id'], execution_fingerprint=identity['execution_fingerprint'])
    if fault in {"legacy", "weights", "adam", "selection", "random"}:
        payload, status = store.load(store.root)
        assert status == "restored"
        if fault == "legacy":
            del payload["assembly_sha256"]
        elif fault == "weights":
            state = payload["best_state_dict"]
            name = next(name for name in state if name.endswith("weight_ih_l0"))
            state[name].flatten()[0] = float("nan")
        elif fault == "adam":
            payload["optimizer_state_dict"]["param_groups"][0]["lr"] *= 2
        elif fault == "selection":
            payload["best_val_loss"] += 1
        else:
            payload["cuda_rng_states"] = [payload["torch_rng_state"].clone()]
        store.save(payload, completed_epoch=1)
    elif fault == "corrupt":
        manifest = json.loads(store.manifest_path.read_text(encoding="utf-8"))
        checkpoint = store.root / manifest["checkpoint_file"]
        checkpoint.write_bytes(checkpoint.read_bytes() + b"injected corruption")
    before = files(source)
    with TestClient(create_app(jobs_dir=jobs, max_workers=1)) as client:
        response = client.post("/jobs/" + source_id + "/retry", json={"reason": "verify CPU recovery"})
        assert response.status_code == 202, response.text
        retry_id = response.json()["job_id"]
        info = _wait_terminal(client, retry_id)
        events = client.get("/jobs/" + retry_id + "/events").json()
        if fault == "none":
            assert info["status"] == "succeeded", info.get("error")
            assert info["summary"]["resumed_from_epoch"] == 1
            assert [e["epoch"] for e in events if e["event"] == "epoch"] == [2]
            assert client.get("/jobs/" + retry_id + "/model").status_code == 200
        else:
            assert info["status"] == "failed" and "FieldSurrogate resume rejected" in info["error"], info
            assert not any(e["event"] == "epoch" for e in events)
            assert client.get("/jobs/" + retry_id + "/model").status_code == 409
    assert before == files(source)


def test_missing_source_cannot_borrow_an_unrelated_indexed_checkpoint(tmp_path):
    data = _dataset(tmp_path / "data.npz")
    _stopped_source(tmp_path / "unrelated", data)
    (tmp_path / "source").mkdir()
    with pytest.raises(ValueError, match="FieldSurrogate resume rejected"):
        execute_field_surrogate(_resume_context(tmp_path / "retry", data, "source"))
    assert not (tmp_path / "retry/events.jsonl").exists()


def test_valid_resume_matches_new_training_and_new_request_does_not_inherit(tmp_path):
    data = _dataset(tmp_path / "data.npz")
    store = _stopped_source(tmp_path / "source", data)
    before = {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}
    fresh = execute_field_surrogate(_context(tmp_path / "fresh", data, epochs=2))
    assert fresh.outputs["summary"]["resumed_from_epoch"] == 0
    resumed = execute_field_surrogate(_resume_context(tmp_path / "retry", data, "source"))
    assert resumed.outputs["summary"]["resumed_from_epoch"] == 1
    assert resumed.outputs["summary"]["resume_source_job_id"] == "source"
    checkpoints = [torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
                   for result in (fresh, resumed)]
    assert checkpoints[0]["history"] == checkpoints[1]["history"]
    for name, value in checkpoints[0]["state_dict"].items():
        assert torch.equal(value, checkpoints[1]["state_dict"][name])
    assert before == {p.name: p.read_bytes() for p in store.root.iterdir() if p.is_file()}


@pytest.mark.parametrize("stop_epoch", [2, 3])
def test_multilayer_dropout_resume_and_final_epoch_match_fresh_training(tmp_path, stop_epoch):
    data = _dataset(tmp_path / "data.npz")

    def configured(context):
        context.payload["parameters"].update(hidden_dims=[4, 3], dropout=0.2, stride=2, batch_size=6, epochs=3)
        return context

    source = configured(_context(tmp_path / "source", data,
        token=_CancelAt("field_surrogate_epoch_complete", occurrence=stop_epoch)))
    with pytest.raises(CancellationRequested):
        execute_field_surrogate(source)
    before = {p.relative_to(tmp_path / "source"): p.read_bytes()
              for p in (tmp_path / "source").rglob("*") if p.is_file()}
    fresh = execute_field_surrogate(configured(_context(tmp_path / "fresh", data)))
    resumed = execute_field_surrogate(configured(_resume_context(tmp_path / "retry", data, "source")))
    assert resumed.outputs["summary"]["resumed_from_epoch"] == stop_epoch
    checkpoints = [torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
                   for result in (fresh, resumed)]
    assert checkpoints[0]["history"] == checkpoints[1]["history"]
    for name, value in checkpoints[0]["state_dict"].items():
        assert torch.equal(value, checkpoints[1]["state_dict"][name])
    import json

    events = [json.loads(line) for line in (tmp_path / "retry/events.jsonl").read_text().splitlines()]
    assert [e["epoch"] for e in events if e["event"] == "epoch"] == list(range(stop_epoch + 1, 4))
    assert before == {p.relative_to(tmp_path / "source"): p.read_bytes()
                      for p in (tmp_path / "source").rglob("*") if p.is_file()}


@pytest.mark.parametrize("replace_first_best", [False, True])
def test_equal_validation_losses_keep_the_first_best_epoch_on_resume(tmp_path, replace_first_best):
    data = _dataset(tmp_path / "data.npz")

    def configured(context):
        # A positive but sub-float32-update learning rate gives real repeated
        # validation values without mocking loss computation or the optimizer.
        context.payload["parameters"].update(lr=1e-30, batch_size=64, epochs=3)
        return context

    source = configured(_context(tmp_path / "source", data,
        token=_CancelAt("field_surrogate_epoch_complete", occurrence=2)))
    with pytest.raises(CancellationRequested):
        execute_field_surrogate(source)
    store = RunCheckpointStore(tmp_path / "source/checkpoints/in_progress",
        component=source.component, node_id=source.node_id, execution_fingerprint=source.execution_fingerprint)
    payload, status = store.load(store.root)
    assert status == "restored" and payload["completed_epoch"] == 2
    assert payload["history"][0]["val_loss"] == payload["history"][1]["val_loss"]
    assert payload["best_epoch"] == 1
    if replace_first_best:
        payload["best_epoch"] = 2
        store.save(payload, completed_epoch=2)
    before = {p.relative_to(tmp_path / "source"): p.read_bytes()
              for p in (tmp_path / "source").rglob("*") if p.is_file()}
    context = configured(_resume_context(tmp_path / "retry", data, "source"))
    if replace_first_best:
        context = replace(context, cancellation_token=_CancelAt("field_surrogate_epoch"))
        with pytest.raises(ValueError, match="FieldSurrogate resume rejected"):
            execute_field_surrogate(context)
        assert not (tmp_path / "retry/events.jsonl").exists()
    else:
        resumed = execute_field_surrogate(context)
        fresh = execute_field_surrogate(configured(_context(tmp_path / "fresh", data)))
        checkpoints = [torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
                       for result in (fresh, resumed)]
        assert checkpoints[0]["best_epoch"] == checkpoints[1]["best_epoch"] == 1
        assert checkpoints[0]["history"] == checkpoints[1]["history"]
        for name, value in checkpoints[0]["state_dict"].items():
            assert torch.equal(value, checkpoints[1]["state_dict"][name])
    assert before == {p.relative_to(tmp_path / "source"): p.read_bytes()
                      for p in (tmp_path / "source").rglob("*") if p.is_file()}


@pytest.mark.parametrize("epochs", [3, 4])
def test_earlier_best_weights_survive_resume_and_completed_training(tmp_path, epochs):
    data = _dataset(tmp_path / "data.npz")

    def configured(context):
        # This tiny deterministic case actually worsens at epoch 3. Do not
        # replace history/losses to manufacture a successful earlier-best case.
        context.payload["parameters"].update(lr=3.0, batch_size=64, epochs=epochs)
        return context

    source = configured(_context(tmp_path / "source", data,
        token=_CancelAt("field_surrogate_epoch_complete", occurrence=3)))
    with pytest.raises(CancellationRequested):
        execute_field_surrogate(source)
    store = RunCheckpointStore(tmp_path / "source/checkpoints/in_progress",
        component=source.component, node_id=source.node_id, execution_fingerprint=source.execution_fingerprint)
    payload, status = store.load(store.root)
    assert status == "restored" and payload["completed_epoch"] == 3
    assert payload["best_epoch"] == 2
    assert payload["history"][2]["val_loss"] > payload["history"][1]["val_loss"]
    assert any(not torch.equal(value, payload["model_state_dict"][name])
               for name, value in payload["best_state_dict"].items())
    before = {p.relative_to(tmp_path / "source"): p.read_bytes()
              for p in (tmp_path / "source").rglob("*") if p.is_file()}
    resumed = execute_field_surrogate(configured(_resume_context(tmp_path / "retry", data, "source")))
    fresh = execute_field_surrogate(configured(_context(tmp_path / "fresh", data)))
    assert resumed.outputs["summary"]["resumed_from_epoch"] == 3
    checkpoints = [torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
                   for result in (fresh, resumed)]
    assert checkpoints[0]["history"] == checkpoints[1]["history"]
    assert checkpoints[0]["best_epoch"] == checkpoints[1]["best_epoch"]
    for name, value in checkpoints[0]["state_dict"].items():
        assert torch.equal(value, checkpoints[1]["state_dict"][name])
        if epochs == 3:
            assert torch.equal(value, payload["best_state_dict"][name])
    assert before == {p.relative_to(tmp_path / "source"): p.read_bytes()
                      for p in (tmp_path / "source").rglob("*") if p.is_file()}


def test_http_three_generations_continue_each_epoch_once_and_keep_sources(tmp_path):
    import yaml
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from tests.service.test_field_candidate_api import _wait_terminal, files

    data = _dataset(tmp_path / "data.npz")
    recipe = yaml.safe_load((Path(__file__).resolve().parents[2]
        / "configs/recipes/field_surrogate_pod_lstm_rbf.yaml").read_text(encoding="utf-8"))
    recipe["nodes"][0]["parameters"].update(n_modes=2, hidden_dims=[4, 3], seq_len=2,
        epochs=3, batch_size=6, stride=2, dropout=0.2)

    from tests.service.ordinary_failure_boundary import runner
    jobs = tmp_path / "jobs"
    sources = []
    protected = {}
    for generation in (1, 2):
        with TestClient(create_app(jobs_dir=jobs, runner=runner('field_epoch'))) as client:
            if generation == 1:
                response = client.post("/production-orders", json={
                    "name": "three generation CPU recovery", "device": "cpu", "recipe_snapshot": recipe,
                    "requested_delivery_format": "onnx", "data_bindings": {"surrogate.training_data": {
                        "artifact_id": "fields", "uri": str(data), "kind": "dataset", "format": "npz"}},
                    "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}})
            else:
                response = client.post(f"/jobs/{sources[-1]}/retry", json={"idempotency_key": "field-generation-two"})
            assert response.status_code == 202, response.text
            job_id = response.json()["job_id"]
            info = _wait_terminal(client, job_id)
            assert info["status"] == "failed" and "injected ordinary field" in info["error"], info
            events = client.get(f"/jobs/{job_id}/events").json()
            assert [event["epoch"] for event in events if event["event"] == "epoch"] == [generation]
            start = next(event for event in events if event["event"] == "run_start")
            assert start["resumed_from_epoch"] == generation - 1
            assert client.get(f"/jobs/{job_id}/model").status_code == 409
        for source_id, original in protected.items():
            assert files(jobs / source_id) == original
        sources.append(job_id)
        protected[job_id] = files(jobs / job_id)

    with TestClient(create_app(jobs_dir=jobs, max_workers=1)) as client:
        request = {"idempotency_key": "field-generation-three"}
        response = client.post(f"/jobs/{sources[-1]}/retry", json=request)
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        info = _wait_terminal(client, job_id)
        assert info["status"] == "succeeded", info.get("error")
        assert info["summary"]["resumed_from_epoch"] == 2
        assert info["summary"]["resume_source_job_id"] == sources[-1]
        events = client.get(f"/jobs/{job_id}/events").json()
        assert [event["epoch"] for event in events if event["event"] == "epoch"] == [3]
        assert client.get(f"/jobs/{job_id}/model").status_code == 200
        card = client.get(f"/jobs/{job_id}/card").json()
        assert client.post(f"/jobs/{sources[-1]}/retry", json=request).json()["job_id"] == job_id
        assert len(client.get("/jobs").json()["jobs"]) == 3
        assert client.get(f"/jobs/{job_id}/events").json() == events
    fresh_context = _context(tmp_path / "fresh", data)
    fresh_context.payload["parameters"] = dict(recipe["nodes"][0]["parameters"])
    fresh = execute_field_surrogate(fresh_context)
    expected = torch.load(fresh.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    actual = torch.load(card["artifacts"]["checkpoint"], map_location="cpu", weights_only=True)
    assert actual["history"] == expected["history"] == card["training"]["history"]
    for name, value in expected["state_dict"].items():
        assert torch.equal(value, actual["state_dict"][name])
    for source_id, original in protected.items():
        assert files(jobs / source_id) == original
