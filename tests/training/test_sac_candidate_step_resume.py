"""Candidate internal step resume preserves child state and direct parent."""

from copy import deepcopy

import pytest
import torch

from dsnnml.training.sac_offline import fit_sac
from tests.training.test_sac_candidate import parent as parent  # noqa: F401


@pytest.mark.parametrize("boundary", [1, 2, 4, 5, 8])
def test_candidate_disk_step_resume_does_not_reinstall_parent(parent, tmp_path, monkeypatch, boundary):  # noqa: F811
    source, data, parameters = deepcopy(parent)
    expected, before = fit_sac(data, parameters, training_id="child-order", candidate=source)
    path, calls = tmp_path / "candidate-step.pt", []
    def save(value):
        calls.append(1)
        if len(calls) == boundary:
            torch.save(value, path)
            raise OSError("test candidate step saved")
    with pytest.raises(OSError, match="candidate step saved"):
        fit_sac(data, parameters, training_id="child-order", candidate=source,
                checkpoint_interval_steps=1, on_step=save, on_episode=lambda _: None)
    original = path.read_bytes()
    monkeypatch.setattr("dsnnml.training.sac_candidate.initialize_candidate",
                        lambda *a, **k: pytest.fail("retry must not reinstall parent"))
    actual, after = fit_sac(data, parameters, training_id="child-order", candidate=source,
                           checkpoint_interval_steps=1, on_step=lambda _: None, on_episode=lambda _: None,
                           resume=torch.load(path, weights_only=True))
    for key in ("history", "updates", "best_episode", "test", "candidate_initialization"):
        assert after[key] == before[key]
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())
    assert path.read_bytes() == original
    assert all(torch.equal(value, parent[0]["weights"]["networks"][name][key])
               for name, state in source["weights"]["networks"].items() for key, value in state.items())
