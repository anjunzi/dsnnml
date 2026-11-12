"""Real long-path receipt publication retains exclusive hard-link semantics."""

import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from dsnnml._paths import io_path
from dsnnml.service.tpe_cnn_execution import _publish


def test_long_receipt_is_exclusive_and_cleans_temporary(tmp_path):
    directory = tmp_path / ("a" * 80) / ("b" * 80) / ("c" * 80)
    io_path(directory).mkdir(parents=True)
    target = directory / "entry.json"
    value = {"proof": "original", "charged_seconds": 10}
    _publish(target, value)
    before = io_path(target).read_bytes()
    assert json.loads(before) == value
    with pytest.raises(FileExistsError):
        _publish(target, {"proof": "replacement"})
    assert io_path(target).read_bytes() == before
    assert [p.name for p in io_path(directory).iterdir()] == ["entry.json"]


def test_long_receipt_link_error_cleans_temporary(tmp_path, monkeypatch):
    directory = tmp_path / ("a" * 80) / ("b" * 80) / ("c" * 80)
    io_path(directory).mkdir(parents=True)

    def denied(*args):
        raise PermissionError("injected link denial")

    monkeypatch.setattr("dsnnml.service.tpe_cnn_execution.os.link", denied)
    with pytest.raises(PermissionError, match="injected link denial"):
        _publish(directory / "entry.json", {"proof": "original"})
    assert not list(io_path(directory).iterdir())


def test_long_committed_replica_replaces_only_unchanged_status(tmp_path):
    from dsnnml.service.tpe_failure_completion import _replicate
    from dsnnml.service.tpe_journal import _bytes

    root = tmp_path / ("a" * 70) / ("b" * 70) / "run"
    directory = root / ("failure-completion-" + "c" * 70)
    io_path(directory).mkdir(parents=True)
    old = {"job_id": "run", "status": "running"}
    entry = {"before_run": old, "finished_at": "2026-10-19T00:00:00+00:00", "error": "failed",
             "status_before_sha256": hashlib.sha256(_bytes(old)).hexdigest()}
    final = {**old, "status": "failed", "finished_at": entry["finished_at"], "error": "failed"}
    io_path(root / "status.json").write_bytes(_bytes(old))
    checks = []
    connection = SimpleNamespace(execute=lambda sql: checks.append(sql))
    repo = SimpleNamespace(get_run_with_order=lambda key: {"run": final},
                           _connect=lambda: nullcontext(connection),
                           _assert_authority=lambda conn, values: checks.append("CAS"))
    _replicate(repo, root, directory, entry, None, capture=lambda *args, **kwargs: ())
    assert checks == ["BEGIN IMMEDIATE", "CAS"]
    assert io_path(root / "status.json").read_bytes() == _bytes(final)
    assert not list(io_path(directory).iterdir())
    # The committed replica can be observed again without another replacement.
    _replicate(repo, root, directory, entry, None, capture=lambda *args, **kwargs: ())


@pytest.mark.parametrize("seeded", [False, True])
def test_long_journal_preserves_identity_revisions_and_budget(tmp_path, seeded):
    from dsnnml.service.tpe_journal import TPEProposalJournal
    from dsnnml.service.tpe_seed_journal import TPESeedJournal
    from tests.service.test_tpe_journal import spec
    from tests.service.test_tpe_seed_journal import setup

    directory = tmp_path / ("a" * 80) / ("b" * 80) / ("c" * 80) / "journal"
    io_path(directory.parent).mkdir(parents=True)
    if seeded:
        source, _ = setup(tmp_path)
        journal = TPESeedJournal(directory, "a" * 64, **source.contract)
        initial = journal.initialize()
        assert journal.read() == initial
        assert initial["reserved_epochs"] == 0
    else:
        journal = TPEProposalJournal(directory, "a" * 64)
        journal.initialize(spec())
        event = journal.propose(0)
        assert journal.propose(1) == {**event, "status": "resume_pending"}
        assert journal.read()["state"]["epoch_budget"]["reserved"] == 0
        before = journal.read()
        inherited = directory.with_name("inherited")
        receipt = journal.inherit_to(inherited, expected_sha256=before["sha256"])
        assert TPEProposalJournal(inherited, journal.identity).read() == before
        assert receipt["historical_reserved_epochs"] == 0
        assert journal.read() == before
    assert str(directory) == str(journal._storage.directory if seeded else journal.directory)
    assert not list(io_path(directory).glob(".pending-*"))
