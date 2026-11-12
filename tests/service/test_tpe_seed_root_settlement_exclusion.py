"""Real SQL serialization; synthetic evidence only, no numerical training."""

import pytest

from dsnnml.service import tpe_seed_root_finalization_settlement as settlement
from dsnnml.service import tpe_seed_root_settlement_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.order_repository import AuthorityChangedError
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_root_completion_verification import ROOT_VERIFICATION_FIELD
from tests.service.test_tpe_seed_root_execution import registered_root


@pytest.mark.parametrize("first", ["direct", "owned"])
def test_settlement_start_and_claim_are_mutually_exclusive(tmp_path, monkeypatch, first):
    repository = registered_root(tmp_path)
    run = repository.get_run("run")
    run[ROOT_VERIFICATION_FIELD] = dict(phase="verified", remaining_seconds=300.,
                                       settlement_performed=True, run_success_authorized=False)
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    before = repository.get_run_with_order("run")
    root = tmp_path / "run"
    context = prepare_seeded_tpe_order(before["order"], root, "run")["context"]
    request = NodeExecutionRequest(f"run:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = supervision._SettlementOwner(repository, request, before, _Deadline(300, None))
    monkeypatch.setattr(settlement, "_evidence_paths", lambda root: [])

    def stop_after_claim(*args, **kwargs):
        raise RuntimeError("claimed; stop before numerical proof")
    monkeypatch.setattr(settlement, "inspect_root_finalization", stop_after_claim)
    if first == "direct":
        with pytest.raises(RuntimeError, match="claimed; stop"):
            settlement.settle_root_finalization(repository, tmp_path, "run")
        with pytest.raises(AuthorityChangedError):
            owner.arm()
        assert not any(path.exists() for path in supervision._paths(root))
        claim = repository.get_run("run")[settlement.ROOT_FINALIZATION_SETTLEMENT_FIELD]
        assert "supervision_sha256" not in claim
    else:
        owner.arm()
        with pytest.raises(ValueError, match="conflicts with owned"):
            settlement.settle_root_finalization(repository, tmp_path, "run")
        assert repository.get_run_with_order("run") == before
        with pytest.raises(RuntimeError, match="claimed; stop"):
            settlement.settle_root_finalization(repository, tmp_path, "run", _expected_before=before)
        claim = repository.get_run("run")[settlement.ROOT_FINALIZATION_SETTLEMENT_FIELD]
        assert claim["supervision_sha256"] == supervision._owner_fields(root, before, True)["supervision_sha256"]
