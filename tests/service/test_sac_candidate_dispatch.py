"""Fail-closed dispatch/stage checks; no processes or training in these tests."""

from types import SimpleNamespace

import pytest

from dsnnml.service.sac_candidate_dispatch import _GuardedStages, dispatch_sac_candidate_node


@pytest.mark.parametrize("job_id", ["../parent", "", None])
def test_invalid_id_cannot_read_authority_or_spawn(tmp_path, job_id):
    repository = SimpleNamespace(get_run_with_order=lambda *a: pytest.fail("must reject ID first"))
    with pytest.raises(ValueError, match="Run ID"):
        dispatch_sac_candidate_node(repository, tmp_path, job_id)


def test_ordinary_run_cannot_enter_candidate_spawn(tmp_path):
    repository = SimpleNamespace(get_run_with_order=lambda *a: {
        "run": dict(job_id="ordinary", status="running", device="cpu", order_id="order"),
        "order": dict(order_id="order")})
    with pytest.raises(ValueError, match="owned running CPU candidate"):
        dispatch_sac_candidate_node(repository, tmp_path, "ordinary")
    assert not (tmp_path / "ordinary").exists()


def test_changed_authority_cannot_write_successful_stage(tmp_path, monkeypatch):
    from dsnnml.service.stage_manifest import StageManifestStore

    def changed():
        raise ValueError("authority changed")

    observer = _GuardedStages(tmp_path / "stages", changed)
    monkeypatch.setattr(StageManifestStore, "succeeded", lambda *a: pytest.fail("must not record success"))
    with pytest.raises(ValueError, match="authority changed"):
        observer.succeeded(None, None)
    assert list((tmp_path / "stages").iterdir()) == []
