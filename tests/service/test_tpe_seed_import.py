"""Actual cross-Run partial tensor import; no training dispatch after import."""

import copy
import os

import pytest

from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_import import import_seeded_search
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import (
    _completed_and_partial_seed_worker,
    _partial_seed_worker,
)


@pytest.mark.skipif(os.name != "nt", reason="Actual stopped CPU seed source")
@pytest.mark.parametrize("complete_first", [False, True])
def test_reserved_partial_seed_import_preserves_source_and_budget(tmp_path, monkeypatch, complete_first):
    repository = owned(tmp_path, real=True,
        worker=_completed_and_partial_seed_worker if complete_first else _partial_seed_worker)
    reserved = reserve_seeded_retry(repository, tmp_path, "run", "child")
    order = repository.get_run_with_order("run")["order"]
    source = prepare_seeded_tpe_order(order, tmp_path / "run", "run")
    target = prepare_seeded_tpe_order(order, tmp_path / "child", "child")
    before, records = _files(tmp_path / "run"), repository.list_runs()
    _forbid_writes(monkeypatch)  # Numerical checks must not train/save/log/index.
    wrong = copy.deepcopy(reserved["plan"]["cost"])
    wrong["search_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pinned"):
        import_seeded_search(source, target, expected_cost=wrong)
    assert not (tmp_path / "child/tpe").exists()
    result = import_seeded_search(source, target, expected_cost=reserved["plan"]["cost"])
    assert result["import_verified"] and not result["recovery_authorized"]
    expected_prior = 4 if complete_first else 2
    assert result["historical_reserved_epochs"] == expected_prior and reserved["reserved_epochs"] == expected_prior + 1
    assert len(result["imports"]) == (2 if complete_first else 1)
    assert result["imports"][-1]["progress"]["completed_epoch"] == 1
    assert _files(tmp_path / "run") == before and repository.list_runs() == records
    copied = _files(tmp_path / "child")
    with pytest.raises(FileExistsError):
        import_seeded_search(source, target, expected_cost=reserved["plan"]["cost"])
    assert _files(tmp_path / "child") == copied and _files(tmp_path / "run") == before


@pytest.mark.parametrize("root_length", [230, 280])
@pytest.mark.parametrize("corrupt_journal", [False, True])
def test_seed_import_long_paths_copy_canonical_chains(tmp_path, monkeypatch, root_length, corrupt_journal):
    """Real importer/filesystem, synthetic journals and numerical proof doubles.

    This locks down I/O and no-overwrite behavior, not tensor validity or a
    recovery authorization. The separate CPU/HTTP tests prove those contracts.
    """
    from types import SimpleNamespace

    from dsnnml._paths import io_path
    from dsnnml.service import tpe_seed_import as module
    from dsnnml.service.tpe_journal import TPEProposalJournal, _bytes

    root = tmp_path / ("x" * max(1, root_length - len(str(tmp_path)) - 1))
    event = {"kind": "completed", "number": 0, "value": 1.}
    snapshot = {"state": {"revision": 0, "history": [event]}, "sha256": "a" * 64,
                "reserved_epochs": 2}
    candidate = {"state": {"revision": 0}, "reserved_epochs": 2}
    checkpoint = {"synthetic": True}
    cost = {"seeds": [{"number": 0, "seed": 7, "checkpoint": checkpoint}]}
    compiled, searches, contexts = {}, {}, {}
    for run_id in ("source", "child"):
        workspace = root / run_id
        io_path(workspace).mkdir(parents=True)
        context = SimpleNamespace(runtime=SimpleNamespace(
            run_id=run_id, local_workspace=lambda path=workspace: path))
        compiled[run_id] = {"context": context}
        contexts[run_id] = context
        storage = TPEProposalJournal(workspace / "tpe/search", "a" * 64)
        seed_storage = TPEProposalJournal(workspace / "tpe/candidate-000/journal", "b" * 64)

        def verified(storage=seed_storage):
            assert io_path(storage.directory / "0000.json").read_bytes() == _bytes(candidate["state"])
            assert io_path(storage.directory.parent / "seed-0000000007/trial-001/checkpoint.pt").read_bytes() == b"synthetic"
            return candidate

        journal = SimpleNamespace(_storage=seed_storage, seed_identity="c" * 64,
                                  read=lambda: candidate, verify=lambda context, check=verified: check())

        def verified_search(context, storage=storage):
            assert io_path(storage.directory / "0000.json").read_bytes() == _bytes(snapshot["state"])
            return snapshot

        searches[run_id] = SimpleNamespace(_storage=storage, read=lambda: snapshot,
            _candidate=lambda history, prior, journal=journal: journal, verify=verified_search)
        if run_id == "source":
            for target, state in ((storage, snapshot["state"]), (seed_storage, candidate["state"])):
                io_path(target.directory).mkdir(parents=True)
                target._publish(state)
    source_file = searches["source"]._candidate([], 0)._storage.directory / "0000.json"
    if corrupt_journal:
        io_path(source_file).write_bytes(_bytes(candidate["state"]) + b"\n")
    before = _files(root / "source")
    calls = []

    def copy_checkpoint(identity, event, source, target, *, expected):
        assert expected == checkpoint and source is contexts["source"] and target is contexts["child"]
        calls.append((identity, event["number"]))
        destination = root / "child/tpe/candidate-000/seed-0000000007/trial-001/checkpoint.pt"
        with io_path(destination).open("xb") as stream:
            stream.write(b"synthetic")
        return {"synthetic": True}

    monkeypatch.setattr(module, "open_seeded_search", lambda value: searches[value["context"].runtime.run_id])
    monkeypatch.setattr(module, "seeded_candidate_context", lambda value, journal, seed: value["context"])
    monkeypatch.setattr(module, "inspect_seed_replay_cost", lambda *args, **kwargs: cost)
    monkeypatch.setattr(module, "import_tpe_checkpoint", copy_checkpoint)
    if corrupt_journal:
        with pytest.raises(ValueError, match="not canonical"):
            import_seeded_search(compiled["source"], compiled["child"], expected_cost=cost)
    else:
        result = import_seeded_search(compiled["source"], compiled["child"], expected_cost=cost)
        assert result["historical_reserved_epochs"] == 2
        assert result["import_verified"] and result["recovery_authorized"] is False
        assert len(result["imports"]) == 1
    assert calls == [("c" * 64, 0)]
    assert _files(root / "source") == before
    copied = _files(root / "child")
    with pytest.raises(FileExistsError):
        import_seeded_search(compiled["source"], compiled["child"], expected_cost=cost)
    assert _files(root / "child") == copied and _files(root / "source") == before
