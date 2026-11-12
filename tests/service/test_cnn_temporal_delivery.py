"""Tiny physical ONNX evaluation and exclusive commit; no public admission."""

import copy
import json
from dataclasses import replace

import numpy as np
import onnxruntime as ort
import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_temporal_delivery import (
    MANIFEST,
    inspect_cnn_temporal_delivery,
    run_cnn_temporal_delivery,
)
from dsnnml.service.cnn_temporal_training import run_cnn_temporal_training
from dsnnml.service.parent_snapshot import decode_snapshot_bytes
from dsnnml.training.streaming_regression import RegressionAccumulator
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import source as source
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_stage import case as case
from tests.service.test_cnn_temporal_training import OPTIONS, Interrupt


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("CPU-only delivery"))


def deliver(case, **kwargs):
    return run_cnn_temporal_delivery(**case, training=OPTIONS, evaluation_batch_size=2, **kwargs)


def paths(case, manifest):
    return inspect_cnn_temporal_delivery(case["workspace"], expected_model_identity=manifest["model_identity"])


def test_real_delivery_best_snapshot_physical_test_metrics_and_no_source_changes(case, monkeypatch):
    before, rng = files(case["parent"]), torch.get_rng_state().clone()
    # A completed training run can be delivered without additional updates.
    trained = run_cnn_temporal_training(**case, training=OPTIONS)
    checkpoint_before = files(case["workspace"] / "cnn_temporal_training")
    initial = copy.deepcopy(trained.fit.model.state_dict())
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("delivery retrained completed model"))
    # Evaluation must use physical histories, never cached feature predictions.
    from dsnnml.service.cnn_temporal_stage import TemporalFeatureStage
    monkeypatch.setattr(TemporalFeatureStage, "window", lambda *a: pytest.fail("delivery used feature windows"))
    manifest = deliver(case)
    output = paths(case, manifest)
    report, card = (json.loads(output[name].read_text(encoding="utf-8")) for name in ("report.json", "card.json"))
    native = decode_snapshot_bytes(output["model.pt"].read_bytes())
    assert not native["resume_supported"]
    assert native["source_required_for_native_reconstruction"]
    assert all(torch.equal(value, native["state_dict"][key]) for key, value in initial.items())
    assert report["training"]["best_epoch"] == trained.fit.best_epoch
    assert report["training"]["history"] == trained.fit.history
    assert report["evaluation"]["sample_count"] == 3
    assert report["evaluation"]["onnx_parity"]["verified_batch_sizes"] == [1, 2]
    assert not report["production_ready"] and not report["encoder_data_independence_verified"]
    assert not card["release_approved"] and card["input"]["shape"] == [None, 48]
    assert {obj["model_identity"] for obj in (manifest, report, card, native)} == {manifest["model_identity"]}
    session = ort.InferenceSession(str(output["model.onnx"]), providers=["CPUExecutionProvider"])
    windows = [trained.stage.data.window("test", i) for i in range(3)]
    x = np.stack([pair[0].reshape(-1) for pair in windows])
    y = np.stack([pair[1] for pair in windows])
    actual = session.run(None, {"grid_history": x})[0]
    with torch.no_grad():
        np.testing.assert_allclose(actual, trained.fit.model(torch.from_numpy(x)).numpy(), rtol=1e-4, atol=1e-5)
    measured = RegressionAccumulator(trained.stage.data.parameters["target_variables"])
    measured.update(actual, y)
    expected, relative = measured.finalize()
    assert report["evaluation"]["metric_validity"] == expected.metric_validity
    assert "rmse" not in report["evaluation"]["summary"]
    assert report["evaluation"]["diagnostics"]["raw_aggregate"]["rmse"] == pytest.approx(expected.rmse)
    assert report["evaluation"]["diagnostics"]["raw_aggregate"]["relative_l2"] == pytest.approx(relative)
    for name, values in expected.per_variable.items():
        assert report["evaluation"]["per_variable"][name] == pytest.approx(values, rel=1e-12, abs=1e-12)
    assert files(case["workspace"] / "cnn_temporal_training") == checkpoint_before
    assert files(case["parent"]) == before and torch.equal(rng, torch.get_rng_state())
    with pytest.raises(FileExistsError):
        deliver(case)
    assert paths(case, manifest) == output


@pytest.mark.parametrize("fault", ["export", "parity", "nonfinite", "wrong_shape", "commit", "cancel_export", "cancel_commit"])
def test_failure_has_no_commit_keeps_epoch_checkpoint_and_retry_has_zero_updates(case, monkeypatch, fault):
    import dsnnml.service.cnn_temporal_delivery as module
    before = files(case["parent"])
    with monkeypatch.context() as patch:
        kwargs = {}
        if fault == "export":
            patch.setattr(torch.onnx, "export", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("export failed")))
        elif fault in {"parity", "nonfinite", "wrong_shape"}:
            original = ort.InferenceSession.run
            def broken(self, *args, **kwargs):
                result = original(self, *args, **kwargs)
                result[0] = result[0] + 100 if fault == "parity" else (result[0] * np.nan if fault == "nonfinite" else result[0][:0])
                return result
            patch.setattr(ort.InferenceSession, "run", broken)
        elif fault == "commit":
            original = module.os.link
            def broken_link(src, dst):
                if str(dst).endswith(MANIFEST):
                    raise OSError("commit failure")
                return original(src, dst)
            patch.setattr(module.os, "link", broken_link)
        else:
            point = "cnn_temporal_after_export" if fault == "cancel_export" else "cnn_temporal_before_delivery_commit"
            kwargs["cancellation_token"] = Interrupt(point)
        with pytest.raises((RuntimeError, ValueError, OSError, CancellationRequested)):
            deliver(case, **kwargs)
    assert not (case["workspace"] / MANIFEST).exists()
    assert not list(case["workspace"].glob(".cnn-temporal-delivery-*"))
    checkpoints = files(case["workspace"] / "cnn_temporal_training")
    assert checkpoints
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("delivery retry updated weights"))
    manifest = deliver(case)
    assert paths(case, manifest)
    assert files(case["workspace"] / "cnn_temporal_training") == checkpoints
    assert files(case["parent"]) == before


@pytest.mark.parametrize("fault", ["model.onnx", "model.pt", "card.json", "report.json", "identity", "path", "run", "size"])
def test_pinned_delivery_inspection_rejects_corruption(case, fault):
    manifest = deliver(case)
    output = paths(case, manifest)
    if fault in output:
        output[fault].write_bytes(b"corrupt")
    else:
        altered = copy.deepcopy(manifest)
        if fault == "identity":
            altered["model_identity"] = "0" * 64
        elif fault == "path":
            altered["generation"] = "../other-run"
        elif fault == "run":
            altered["run_id"] = "other-run"
        else:
            altered["files"]["model.onnx"]["size_bytes"] = True
        (case["workspace"] / MANIFEST).write_text(json.dumps(altered), encoding="utf-8")
    with pytest.raises(ValueError):
        paths(case, manifest)


@pytest.mark.parametrize("batch", [0, True, 257, 1.5])
def test_invalid_evaluation_batch_rejected_before_training(tmp_path, batch, monkeypatch):
    import dsnnml.service.cnn_temporal_delivery as module
    monkeypatch.setattr(module, "run_cnn_temporal_training", lambda *a, **k: pytest.fail("invalid batch started training"))
    with pytest.raises(ValueError):
        run_cnn_temporal_delivery(None, tmp_path, None, None, {}, expected_source_identity="0" * 64,
                                  evaluation_batch_size=batch)


def test_concurrent_commit_is_not_replaced_or_removed(case, monkeypatch):
    import dsnnml.service.cnn_temporal_delivery as module
    original = module.os.link
    def competitor(src, dst):
        if str(dst).endswith(MANIFEST):
            dst.write_bytes(b"another completed delivery")
        return original(src, dst)
    monkeypatch.setattr(module.os, "link", competitor)
    with pytest.raises(FileExistsError):
        deliver(case)
    assert (case["workspace"] / MANIFEST).read_bytes() == b"another completed delivery"
    assert not list(case["workspace"].glob(".cnn-temporal-delivery-*"))
    assert files(case["workspace"] / "cnn_temporal_training")


def test_cleanup_failure_does_not_mask_original_or_create_commit(case, monkeypatch, caplog):
    import dsnnml.service.cnn_temporal_delivery as module
    monkeypatch.setattr(torch.onnx, "export", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("original export failure")))
    monkeypatch.setattr(module.shutil, "rmtree", lambda *a, **k: (_ for _ in ()).throw(OSError("cleanup denied")))
    with pytest.raises(RuntimeError, match="original export failure"):
        deliver(case)
    assert not (case["workspace"] / MANIFEST).exists()
    assert "uncommitted staging cleanup failed" in caplog.text


def test_snapshot_roundtrip_failure_cannot_publish(case, monkeypatch):
    import dsnnml.service.cnn_temporal_delivery as module
    decode = module.decode_snapshot_bytes
    def broken(raw):
        value = decode(raw)
        value["best_epoch"] = -1
        return value
    monkeypatch.setattr(module, "decode_snapshot_bytes", broken)
    with pytest.raises(ValueError, match="persisted inference snapshot"):
        deliver(case)
    assert not (case["workspace"] / MANIFEST).exists()
    assert not list(case["workspace"].glob(".cnn-temporal-delivery-*"))


def test_model_mutation_during_export_is_rejected(case, monkeypatch):
    export = torch.onnx.export
    def changed(model, *args, **kwargs):
        with torch.no_grad():
            next(model.network.parameters()).add_(.1)
        return export(model, *args, **kwargs)
    monkeypatch.setattr(torch.onnx, "export", changed)
    with pytest.raises(ValueError, match="selected model changed"):
        deliver(case)
    assert not (case["workspace"] / MANIFEST).exists()


def test_physical_budget_checked_before_export(case, monkeypatch):
    import dsnnml.service.cnn_temporal_delivery as module
    result = run_cnn_temporal_training(**case, training=OPTIONS)
    # No large allocation: shape-only proxy exercises the pre-export estimate.
    class LargeGridShape:
        shape = (18, 2, 100000, 100000)
    altered = replace(result, stage=replace(result.stage, data=replace(result.stage.data, grids=LargeGridShape())))
    monkeypatch.setattr(module, "run_cnn_temporal_training", lambda *a, **k: altered)
    with pytest.raises(ValueError, match="physical evaluation batch estimate"):
        deliver(case)
    assert not (case["workspace"] / MANIFEST).exists()
