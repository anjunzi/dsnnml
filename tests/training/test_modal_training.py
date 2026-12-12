import copy

import numpy as np
import onnxruntime as ort
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.training.modal_data import prepare_modal_partitions
from dsnnml.training.modal_training import fit_modal_compensator
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.trainer import TrainerConfig
from tests.training.test_modal_data import fixture


class InterruptedFit(BaseException):
    pass


def test_two_epoch_interruption_matches_continuous(tmp_path, monkeypatch):
    pod, fields = fixture()
    fields = fields.repeat(4, 1)
    common = dict(n_low=1, train_rows=[0, 1, 2, 3], validation_rows=[4, 5], holdout_rows=[6, 7],
                  hidden=4, seed=19, batch_size=2)
    _, numeric = prepare_modal_partitions(pod, fields, n_low=1, train_rows=common["train_rows"],
        validation_rows=common["validation_rows"], holdout_rows=common["holdout_rows"])
    common["source_evidence"] = dict(numeric_identity=numeric, metadata={"basis_version": "1", "unit": "m"})
    def config(name):
        return TrainerConfig(epochs=2, device="cpu", checkpoint_dir=str(tmp_path / name),
                             output_variables=["mode1", "mode2"])
    expected, continuous, fingerprint = fit_modal_compensator(pod, fields, config=config("full"), **common)
    source = RunCheckpointStore(tmp_path / "resume", component="ModalTruncationCompensator",
                                node_id="modal", execution_fingerprint="test-modal", run_id="source")
    original = source.save
    def interrupt(payload, **kwargs):
        result = original(payload, **kwargs)
        if kwargs["completed_epoch"] == 1:
            raise InterruptedFit("injected after committed epoch")
        return result
    with monkeypatch.context() as patch:
        patch.setattr(source, "save", interrupt)
        with pytest.raises(InterruptedFit, match="injected"):
            fit_modal_compensator(pod, fields, config=config("interrupted"), resume_store=source, **common)
    original_files = {path: path.read_bytes() for path in source.root.iterdir() if path.is_file()}
    for change in ("fields", "mean", "basis", "partition", "hidden", "seed", "source"):
        changed_pod, changed_fields, changed = copy.deepcopy(pod), fields.clone(), copy.deepcopy(common)
        if change == "fields":
            changed_fields[0, 0] += .5
        elif change == "mean":
            changed_pod.field_mean[0] += .5
        elif change == "basis":
            changed_pod.basis[:, [0, 1]] = changed_pod.basis[:, [1, 0]]
        elif change == "partition":
            changed["train_rows"].reverse()
        elif change == "hidden":
            changed["hidden"] = 5
        elif change == "seed":
            changed["seed"] = 20
        else:
            changed["source_evidence"]["metadata"]["unit"] = "cm"
        rejected = RunCheckpointStore(tmp_path / ("reject-" + change), component="ModalTruncationCompensator",
                                      node_id="modal", execution_fingerprint="test-modal", run_id="rejected")
        before_rng = torch.get_rng_state().clone()
        with pytest.raises(ValueError, match="fingerprint_mismatch|numeric identity"):
            fit_modal_compensator(changed_pod, changed_fields, config=config("reject-best-" + change),
                resume_store=rejected, resume_source_root=source.root, resume_source_job_id="source",
                require_resume=True, **changed)
        assert torch.equal(before_rng, torch.get_rng_state())
        assert not rejected.manifest_path.exists()
        assert original_files == {path: path.read_bytes() for path in original_files}
    target = RunCheckpointStore(tmp_path / "target", component="ModalTruncationCompensator",
                                node_id="modal", execution_fingerprint="test-modal", run_id="target")
    actual, resumed, identity = fit_modal_compensator(pod, fields, config=config("restored"),
        resume_store=target, resume_source_root=source.root, resume_source_job_id="source",
        require_resume=True, **common)
    assert resumed.resumed_from_epoch == 1
    assert resumed.history == continuous.history and identity == fingerprint
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())
    path = tmp_path / "trained-modal.onnx"
    actual.eval()
    torchscript_export(actual, (torch.ones(1, 1),), str(path), input_names=["a_low"], output_names=["a_high"],
                      dynamic_axes={"a_low": {0: "batch"}, "a_high": {0: "batch"}}, opset_version=18, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        for size in (1, 3):
            inputs = torch.arange(size, dtype=torch.float32).reshape(size, 1)
            np.testing.assert_allclose(session.run(None, {"a_low": inputs.numpy()})[0],
                                       actual(inputs).numpy(), rtol=1e-6, atol=1e-6)
