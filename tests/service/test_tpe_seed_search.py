"""Two-candidate/two-seed real CPU search-ledger acceptance."""

import pytest

from dsnnml.service.cnn_execution import _parameters, execute_cnn_field
from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint
from dsnnml.service.tpe_seed_search import TPESeedSearch
from tests.service.test_cnn_resume import _context, _data
from tests.service.test_tpe_cnn_completion import forbid_training
from tests.training.test_tpe_seed_observation import setup as contract


def setup(tmp_path, *, epochs=1, max_reserved_epochs=4):
    spec, _, policy = contract()
    data = _data(tmp_path / "data.npz")
    search = TPESeedSearch(tmp_path / "search", "a" * 64, spec, policy,
                           epochs=epochs, max_reserved_epochs=max_reserved_epochs)
    search.initialize()
    contexts = {}

    def context(candidate, seed):
        event = candidate.contract["history"][-1]
        key = (event["number"], seed)
        if key not in contexts:
            root = candidate._storage.directory.parent / f"seed-{seed:010d}" / f"trial-{event['number'] + 1:03d}"
            value = _context(root, data, parameters={"seed": seed, "epochs": epochs, "channels": [2], **event["params"]})
            value.execution_fingerprint = candidate_fingerprint(candidate.seed_identity, event, _parameters(value))
            contexts[key] = value
        return contexts[key]
    return search, context


def train_candidate(search, context):
    candidate = search.candidate(context)
    for seed in (3, 7):
        snapshot = candidate.read()
        candidate.advance(snapshot["state"]["revision"], lambda s: context(candidate, s))
        execute_cnn_field(context(candidate, seed), _selection_only=True)
        candidate.advance(snapshot["state"]["revision"] + 1, lambda s: context(candidate, s), complete=True)
    return candidate


def test_two_candidates_derive_cumulative_budget_and_replay_aggregates(tmp_path, monkeypatch):
    search, context = setup(tmp_path)
    snapshot = search.read()
    counts = []
    while snapshot["decision"]["status"] != "complete":
        if snapshot["decision"]["status"] == "resume_pending":
            candidate = train_candidate(search, context)
            counts.append((candidate.prior, search.read()["reserved_epochs"]))
        snapshot = search.advance(snapshot["state"]["revision"], context)
    assert counts == [(0, 2), (2, 4)]
    assert len(snapshot["state"]["completed"]) == 2
    forbid_training(monkeypatch)
    reopened = TPESeedSearch(search._storage.directory, "a" * 64, **search.contract)
    assert reopened.verify(context) == snapshot
    assert reopened.advance(snapshot["state"]["revision"], context) == snapshot
    assert snapshot["reserved_epochs"] == snapshot["completed_reserved_epochs"] == 4


def test_incomplete_seed_cannot_feed_sampler_or_reset_reservation(tmp_path):
    search, context = setup(tmp_path)
    search.advance(0, context)
    candidate = search.candidate(context)
    candidate.advance(0, lambda s: context(candidate, s))
    before = search.read()
    assert before["reserved_epochs"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        search.advance(1, context)
    reopened = search.candidate(context)
    with pytest.raises(ValueError, match="already reserved"):
        reopened.advance(1, lambda s: context(reopened, s))
    assert search.read() == before


def test_aggregate_publication_failure_retries_without_training(tmp_path, monkeypatch):
    search, context = setup(tmp_path)
    search.advance(0, context)
    train_candidate(search, context)
    before = search.read()
    forbid_training(monkeypatch)
    with monkeypatch.context() as patch:
        def fail(state):
            raise OSError("aggregate publication failed")
        patch.setattr(search._storage, "_publish", fail)
        with pytest.raises(OSError):
            search.advance(1, context)
    assert search.read() == before
    after = search.advance(1, context)
    assert len(after["state"]["completed"]) == 1 and after["reserved_epochs"] == 2
    with pytest.raises(ValueError, match="stale"):
        search.advance(1, context)


def test_changed_completed_checkpoint_blocks_new_candidate(tmp_path, monkeypatch):
    search, context = setup(tmp_path)
    search.advance(0, context)
    candidate = train_candidate(search, context)
    completed = search.advance(1, context)
    next(context(candidate, 3).runtime.local_workspace().rglob("*.pt")).write_bytes(b"corrupt")
    forbid_training(monkeypatch)
    with pytest.raises((ValueError, OSError)):
        search.advance(completed["state"]["revision"], context)
    assert search.read() == completed


@pytest.mark.parametrize("change", ["budget", "identity", "policy"])
def test_reopened_contract_changes_rejected(tmp_path, change):
    search, _ = setup(tmp_path)
    options = dict(search.contract)
    identity = "a" * 64
    if change == "budget":
        options["max_reserved_epochs"] = 5
    elif change == "identity":
        identity = "b" * 64
    else:
        options["repetitions"] = {**options["repetitions"], "aggregation": "worst"}
    reopened = TPESeedSearch(search._storage.directory, identity, **options)
    with pytest.raises(ValueError, match="contract"):
        reopened.read()


def relocate_search(tmp_path, search, context, length):
    """Copy a prepared fixture to a long path; retain original dataset and identities."""
    import shutil
    from dataclasses import replace

    from dsnnml._paths import io_path
    from dsnnml.service.node_runner import NodeRuntimeResources

    entries = [p for p in tmp_path.iterdir() if p.name == "search" or p.name.startswith("candidate-")]
    destination = tmp_path / ("x" * max(1, length - len(str(tmp_path)) - 1))
    io_path(destination).mkdir()
    for path in entries:
        shutil.copytree(io_path(path), io_path(destination / path.name))
    relocated = TPESeedSearch(destination / "search", search._storage.identity, **search.contract)

    def relocated_context(candidate, seed):
        source_candidate = search._candidate(candidate.contract["history"], candidate.prior)
        original = context(source_candidate, seed)
        workspace = destination / original.runtime.local_workspace().relative_to(tmp_path)
        return replace(original, runtime=NodeRuntimeResources.from_local_workspace(
            original.runtime.run_id, workspace, device="cpu", metadata=original.runtime.metadata))

    return relocated, relocated_context


@pytest.mark.parametrize("length", [240, 280])
def test_long_search_keeps_pending_reservation_and_missing_checkpoint_rejection(tmp_path, monkeypatch, length):
    from dsnnml.service.tpe_seed_replay_cost import inspect_seed_replay_cost
    from tests.service.test_cnn_progress_inspection import _files

    search, context = setup(tmp_path)
    search.advance(0, context)
    candidate = search.candidate(context)
    candidate.advance(0, lambda s: context(candidate, s))
    expected = search.read()
    relocated, relocated_context = relocate_search(tmp_path, search, context, length)
    before = _files(tmp_path)
    forbid_training(monkeypatch)
    assert relocated.read() == expected
    assert relocated.read()["reserved_epochs"] == 1
    assert relocated.verify(relocated_context) == expected
    with pytest.raises(ValueError, match="already reserved"):
        relocated.candidate(relocated_context).advance(1, lambda s: relocated_context(
            relocated.candidate(relocated_context), s))
    with pytest.raises(ValueError):
        inspect_seed_replay_cost(relocated, relocated_context)
    assert _files(tmp_path) == before


@pytest.mark.parametrize("length", [240, 280])
def test_long_search_initialization_and_candidate_are_single_use(tmp_path, length):
    from dsnnml._paths import io_path

    original, _ = setup(tmp_path)
    root = tmp_path / ("x" * max(1, length - len(str(tmp_path)) - 1))
    io_path(root).mkdir()
    search = TPESeedSearch(root / "search", original._storage.identity, **original.contract)

    def no_progress(*args):
        raise AssertionError("empty ledger cannot inspect numerical progress")

    assert search.initialize()["reserved_epochs"] == 0
    search.advance(0, no_progress)
    candidate = search.candidate(no_progress)
    assert io_path(candidate._storage.directory).is_dir()
    assert search.candidate(no_progress).read() == candidate.read()
    with pytest.raises(FileExistsError):
        search.initialize()
    assert search.read()["reserved_epochs"] == 0
