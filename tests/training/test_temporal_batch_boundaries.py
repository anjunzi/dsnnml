"""Exercise admission and cancellation at the actual training entry points."""

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from tests.training.test_temporal_batch_resume import make_fit


@pytest.mark.parametrize("kind", ["ordinary", "candidate"])
def test_cancel_after_saved_update_before_next_window(tmp_path, kind):
    fit, _ = make_fit(tmp_path, kind)
    token, saved = CancellationToken(), []

    def persist(state):
        saved.append(state)
        token.request("test persisted complete window batch")

    with pytest.raises(CancellationRequested) as exc:
        fit(checkpoint_interval_batches=1, on_batch=persist,
            on_epoch=lambda _: pytest.fail("canceled before validation"), check=token.raise_if_requested)
    assert exc.value.safe_point == ("temporal_train_batch_complete" if kind == "ordinary"
                                    else "temporal_candidate_train_batch_complete")
    assert len(saved) == 1 and saved[0]["completed_epoch"] == 0 and saved[0]["completed_batches"] == 1


@pytest.mark.parametrize("kind", ["ordinary", "candidate"])
@pytest.mark.parametrize("problem", ["loss", "step", "order", "source", "interval", "no_opt_in"])
def test_bad_partial_state_never_updates_adam(tmp_path, monkeypatch, kind, problem):
    fit, _ = make_fit(tmp_path, kind)
    saved = []

    def stop(state):
        saved.append(state)
        raise OSError("test first update committed")

    with pytest.raises(OSError, match="committed"):
        fit(checkpoint_interval_batches=1, on_batch=stop, on_epoch=lambda _: None)
    state = saved[0]
    if problem == "loss":
        state["batch_progress"]["train_total"] = -1.
    elif problem == "step":
        state["optimizer_state_dict"]["state"][0]["step"].add_(1)
    elif problem == "order":
        state["batch_progress"]["permutation"] = state["batch_progress"]["permutation"].flip(0)
    elif problem == "source":
        state["context"]["parent_identity" if kind == "candidate" else "source_identity"] = "changed"
    elif problem == "interval":
        state["checkpoint_interval_batches"] = 2
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("must reject before Adam update"))
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit(resume=state, **({} if problem == "no_opt_in" else
                            dict(checkpoint_interval_batches=1, on_batch=lambda _: None, on_epoch=lambda _: None)))
    assert torch.equal(rng, torch.get_rng_state())
