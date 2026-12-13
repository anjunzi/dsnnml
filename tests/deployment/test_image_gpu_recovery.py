"""GPU explicit retry rejects semantically invalid, re-signed tiny checkpoints."""
import pytest
import torch

from dsnnml.service.cnn_execution import execute_cnn_field
from tests.service.test_cnn_resume import _context, _damage, _data, _interrupted, _store


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA hardware")
@pytest.mark.parametrize("fault", ["model_tensor", "optimizer_variance", "torch_rng_state"])
def test_gpu_explicit_retry_rejects_corruption_before_training(tmp_path, monkeypatch, fault):
    data = _data(tmp_path / "data.npz")
    source = _context(tmp_path / "source", data, device="cuda:0")
    payload = _interrupted(source)
    _damage(payload, fault)
    _store(source).save(payload, completed_epoch=1)
    checkpoint_root = source.runtime.local_workspace() / "checkpoints"
    before = {p.relative_to(checkpoint_root): p.read_bytes()
              for p in checkpoint_root.rglob("*") if p.is_file()}

    def no_update(*args, **kwargs):
        pytest.fail("invalid explicit GPU checkpoint must not train from scratch")

    monkeypatch.setattr(torch.optim.Adam, "step", no_update)
    with pytest.raises(ValueError):
        execute_cnn_field(_context(tmp_path / "retry", data, source="source", device="cuda:0"))
    assert before == {p.relative_to(checkpoint_root): p.read_bytes()
                      for p in checkpoint_root.rglob("*") if p.is_file()}
