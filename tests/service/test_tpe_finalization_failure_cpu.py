"""Real minimal root evidence with a one-shot final acceptance failure."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service import tpe_completion, tpe_lifecycle
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_root_dispatch import _setup


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("mode", ["timeout", "cancel"])
def test_real_finalization_failure_closes_without_rewriting_published_evidence(tmp_path, monkeypatch, mode):
    repository, root = _setup(tmp_path)
    token = CancellationToken()
    acceptance = tpe_completion.evaluate_acceptance
    captured = {}

    def fail_once(*args, **kwargs):
        result = acceptance(*args, **kwargs)
        if not captured:
            run = repository.get_run(root.name)
            captured["publication"] = run["tpe_publication"]
            captured["settlement"] = run["tpe_publication_settlement"]
            captured["card"] = (root / "card.json").read_bytes()
            if mode == "timeout":
                # Exercise actual closure; deterministic budget boundaries have
                # separate simulated-clock tests, with no wall-clock sleeps.
                raise TimeoutError("injected final acceptance timeout")
            token.request("cancel after real final acceptance")
        return result

    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", fail_once)
    final = tpe_lifecycle.execute_tpe_lifecycle(repository, tmp_path, root.name, cancellation_token=token)
    assert captured
    assert final["status"] == ("failed" if mode == "timeout" else "canceled")
    assert final["tpe_publication"] == captured["publication"]
    assert final["tpe_publication_settlement"] == captured["settlement"]
    assert (root / "card.json").read_bytes() == captured["card"]
    cost = final["tpe_finalization"]
    assert cost["phase"] == final["status"]
    assert cost["charged_seconds"] >= captured["settlement"]["charged_seconds"]
    assert cost["remaining_seconds"] <= captured["settlement"]["remaining_seconds"]
    assert cost["reserved_epochs"] == captured["settlement"]["reserved_epochs"]
    assert "tpe_completion" not in final
    snapshot = _files(root)
    with pytest.raises(ValueError, match="intent differs"):
        tpe_completion.close_tpe_finalization_failure(
            repository, tmp_path, root.name, error="changed owner replay"
        )
    assert tpe_completion.close_tpe_finalization_failure(
        repository, tmp_path, root.name, error=final["error"]
    )[0] == final
    assert repository.get_run(root.name) == final and _files(root) == snapshot
    with pytest.raises(ValueError, match="consumed|unconfirmed"):
        tpe_completion.complete_tpe_run(repository, tmp_path, root.name)
    with pytest.raises(ValueError):
        tpe_lifecycle.execute_tpe_lifecycle(repository, tmp_path, root.name)
    assert repository.get_run(root.name) == final and _files(root) == snapshot
