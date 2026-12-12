"""An earlier failed ancestor must stay fixed while a later one is read."""

from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_repeated_pretraining import repeated_failure


@pytest.mark.parametrize("fault", ["manifest", "checkpoint"])
def test_ancestor_change_during_direct_phase_read_is_refused(tmp_path, monkeypatch, fault):
    order, jobs, repository = repeated_failure(tmp_path)
    earliest = (next((jobs / "source/stages").glob("*.json")) if fault == "manifest"
                else jobs / "source/checkpoints/in_progress/late.pt")
    direct = next((jobs / "pending-child/stages").glob("*.json"))
    saved = earliest.read_bytes() if fault == "manifest" else b"synthetic late progress"
    original, reads, changed = Path.open, [], []

    def opened(path, *args, **kwargs):
        if path == direct and args and args[0] == "rb":
            reads.append(path)
            # First read selects the direct failed phase. The next read of
            # this same file occurs after the older phase was observed.
            if len(reads) == 2:
                earliest.parent.mkdir(parents=True, exist_ok=True)
                earliest.write_bytes(saved + b" ")
                changed.append({name: snapshot(jobs / name) for name in ("source", "pending-child")})
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", opened)
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.prepare_recovery(repository, "pending-child", order)
    assert len(changed) == 1 and earliest.read_bytes() == saved + b" "
    assert all(snapshot(jobs / name) == files for name, files in changed[0].items())
