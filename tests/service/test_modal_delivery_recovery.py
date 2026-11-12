import pytest
import torch

from dsnnml.export.modal_exporter import export_modal_onnx
from dsnnml.service import modal_dataset as module
from dsnnml.service.modal_snapshot import save_modal_snapshot, validate_modal_snapshot
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.trainer import TrainerConfig
from tests.service.test_modal_dataset import artifact


def test_completed_training_survives_postcheck_failure(tmp_path, monkeypatch):
    ref = artifact(tmp_path)
    source = RunCheckpointStore(tmp_path / "resume", component="ModalTruncationCompensator",
                                node_id="modal", execution_fingerprint="same", run_id="source")
    config = TrainerConfig(epochs=2, device="cpu", checkpoint_dir=str(tmp_path / "best"),
                           output_variables=["mode1", "mode2"])
    read = module._read
    calls = []
    def fail_final(*args):
        calls.append(1)
        if len(calls) == 3:
            raise ValueError("injected final source check failure")
        return read(*args)
    with monkeypatch.context() as patch:
        patch.setattr(module, "_read", fail_final)
        with pytest.raises(ValueError, match="final source"):
            module.train_modal_dataset(ref, n_low=1, config=config, hidden=4, batch_size=2,
                                       seed=19, resume_store=source)
    assert source.manifest_path.exists()
    expected = torch.load(tmp_path / "best" / "best.pt", weights_only=True)
    target = RunCheckpointStore(tmp_path / "target", component="ModalTruncationCompensator",
                                node_id="modal", execution_fingerprint="same", run_id="target")
    def unexpected_step(*args, **kwargs):
        pytest.fail("completed checkpoint must not retrain")
    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.AdamW, "step", unexpected_step)
        model, result, identity = module.train_modal_dataset(ref, n_low=1, config=config,
            hidden=4, batch_size=2, seed=19, resume_store=target, resume_source_root=source.root,
            resume_source_job_id="source", require_resume=True)
    assert result.resumed_from_epoch == 2 and len(result.history) == 2
    assert identity["source"]["checksum"] == ref["checksum"]
    assert source.manifest_path.exists()
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in expected.items())
    snapshot = save_modal_snapshot(tmp_path / "delivered.pt", model, identity)
    validate_modal_snapshot(torch.load(snapshot, weights_only=True), model, identity)
    report = export_modal_onnx(tmp_path / "delivered.onnx", model, identity, torch.tensor([[0.], [3.], [6.]]))
    assert report["consistency_samples"] == 3 and not report["full_field_reconstruction"]
    assert source.manifest_path.exists()  # Only the overall executor may finalize recovery cleanup.
