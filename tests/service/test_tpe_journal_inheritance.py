"""Inherited proposals remain the same search, not a reset sampler or budget."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.tpe_journal import TPEProposalJournal
from tests.service.test_tpe_journal import create


def test_inherited_pending_retains_exact_history_and_budget(tmp_path):
    journal = create(tmp_path)
    event = journal.propose(0)
    before = journal.read()
    target = tmp_path / "inherited"
    receipt = journal.inherit_to(target, expected_sha256=before["sha256"])
    inherited = TPEProposalJournal(target, journal.identity)
    assert inherited.read() == before
    assert inherited.propose(1) == {**event, "status": "resume_pending"}
    assert receipt["historical_reserved_epochs"] == 0
    assert receipt["recovery_authorized"] is False
    assert journal.read() == before
    with pytest.raises(FileExistsError):
        journal.inherit_to(target, expected_sha256=before["sha256"])


def test_wrong_pin_and_cancellation_do_not_create_target(tmp_path):
    journal = create(tmp_path)
    target = tmp_path / "inherited"
    with pytest.raises(ValueError, match="pin"):
        journal.inherit_to(target, expected_sha256="0" * 64)
    assert not target.exists()
    token = CancellationToken()
    token.request("cancel before copy")
    with pytest.raises(CancellationRequested):
        journal.inherit_to(target, expected_sha256=journal.read()["sha256"], cancellation_token=token)
    assert not target.exists()


@pytest.mark.parametrize("fault", ["source_change", "publish_failure"])
def test_incomplete_inheritance_never_reopens_as_fresh(tmp_path, monkeypatch, fault):
    journal = create(tmp_path)
    before = journal.read()
    original = TPEProposalJournal._publish
    target = tmp_path / "inherited"

    def publication(self, state):
        original(self, state)
        if self.directory == target:
            if fault == "source_change":
                journal.propose(0)
            else:
                raise OSError("injected inheritance publication failure")

    monkeypatch.setattr(TPEProposalJournal, "_publish", publication)
    with pytest.raises((ValueError, OSError)):
        journal.inherit_to(target, expected_sha256=before["sha256"])
    assert target.exists()
    with pytest.raises(FileExistsError):
        journal.inherit_to(target, expected_sha256=journal.read()["sha256"])
