"""Nested real planner calls with mocked numerical/storage leaves, not admission."""

import copy
from types import SimpleNamespace

from dsnnml.service import tpe_delivery_audit as audit
from dsnnml.service import tpe_retry_plan as planning


def test_nested_history_plans_revalidate_source_once_per_read_only_operation(tmp_path, monkeypatch):
    calls = []
    repository = SimpleNamespace(get_run_with_order=lambda key: {"order": {}})
    authority = {"identity": "fixture", "journal_sha256": "journal", "remaining_seconds": 60.,
                 "charged_seconds": 5., "reserved_epochs": 0}
    monkeypatch.setattr(audit, "_snapshot", lambda *args: {"all_files_and_authority": "unchanged"})
    monkeypatch.setattr(planning, "prepare_tpe_order", lambda *args: {"context": None, "max_reserved_epochs": 10})

    class Journal:
        def __init__(self, *args):
            pass

        def read(self):
            return {"sha256": "journal", "state": {"receipts": [], "epoch_budget": {"reservations": []}}}

    monkeypatch.setattr(planning, "TPEProposalJournal", Journal)

    def stopped(repo, root, source, child, **kwargs):
        calls.append(source)
        if source == "parent":
            # Repeated source-evidence passes in the real historical call chain.
            for _ in range(4):
                planning.plan_tpe_retry(repo, root, "root", "parent", _historical=True)
        return copy.deepcopy(authority)

    monkeypatch.setattr(planning, "inspect_stopped_tpe_retry", stopped)
    for count in (1, 2):
        result = planning.plan_tpe_retry(repository, tmp_path, "parent", "child")
        assert result["planned_reserved_epochs"] == 0 and not result["recovery_authorized"]
        # Each full proof retains its before/after source validation. Repeated
        # nested requests share that proof only within this outer operation.
        assert calls.count("root") == 2 * count
        assert calls.count("parent") == 2 * count
        assert audit._CURRENT.get() is None
