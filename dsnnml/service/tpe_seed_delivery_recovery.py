"""One-shot import of completed seeded searches for delivery, never training."""

import copy
import math
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_failure_completion import _final
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_audit import reuse_seeded_import_evidence
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_delivery_failure import inspect_seeded_delivery_failure
from dsnnml.service.tpe_seed_delivery_source import RECOVERY_FIELD
from dsnnml.service.tpe_seed_import import import_seeded_search
from dsnnml.service.tpe_seed_replay_cost import inspect_seed_replay_cost
from dsnnml.service.tpe_seed_retry_plan import open_seeded_search, seeded_candidate_context
from dsnnml.service.tpe_seed_settlement import (
    DELIVERY_FIELD,
    EXPORT_SETTLEMENT_FIELD,
    PUBLICATION_FIELD,
    PUBLICATION_SETTLEMENT_FIELD,
)


def _numerical(order, root, run_id, reserved, token):
    compiled = prepare_seeded_tpe_order(order, root / run_id, run_id)
    compiled["context"].cancellation_token = token
    search = open_seeded_search(compiled)
    snapshot = search.read()
    carried = reserved - snapshot["reserved_epochs"]
    cost = inspect_seed_replay_cost(search, lambda journal, seed: seeded_candidate_context(compiled, journal, seed),
        cancellation_token=token, inherited_replay_reserved_epochs=carried)
    if (snapshot["decision"]["status"] != "complete" or cost["planned_reserved_epochs"] != reserved
            or any(item["additional_reserved_epochs"] for item in cost["seeds"])):
        raise ValueError("delivery recovery requires fully trained search without replay training")
    return compiled, cost, carried


def inspect_delivery_recovery_source(repository, root, source_id, *, cancellation_token=None):
    """Direct parent owns budget; a failed import never supplies partial weights."""
    run = repository.get_run_with_order(source_id)["run"]
    if run.get("attempt") == 1 and "tpe_seed_root_export_settlement" in run:
        from dsnnml.service.tpe_seed_root_delivery_failure import (
            inspect_seeded_root_delivery_failure,
        )
        return inspect_seeded_root_delivery_failure(repository, root, source_id,
            cancellation_token=cancellation_token, _closed=True)
    if run.get(RECOVERY_FIELD, {}).get("phase") == "import_failed":
        from dsnnml.service.tpe_seed_delivery_import_failure import inspect_delivery_import_failure
        return inspect_delivery_import_failure(repository, root, source_id,
            cancellation_token=cancellation_token, _closed=True)
    return inspect_seeded_delivery_failure(repository, root, source_id,
        cancellation_token=cancellation_token, _closed=True)


def prepare_seeded_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Consume a clean child, inherit all budget, and import complete checkpoints."""
    root = Path(jobs_root).absolute()
    authorities = capture_seeded_retry_chain(repository, root, source_id, child_id,
                                             cancellation_token=cancellation_token)
    source, child = authorities[-2:]
    if any(key.startswith("tpe_") for key in child["run"]):
        raise ValueError("delivery recovery requires an unused child")
    bill = source["run"].get(PUBLICATION_SETTLEMENT_FIELD, source["run"].get(EXPORT_SETTLEMENT_FIELD))
    if source["run"].get("attempt") == 1:
        bill = source["run"].get("tpe_seed_root_publication_settlement",
                                 source["run"].get("tpe_seed_root_export_settlement"))
    if source["run"].get(RECOVERY_FIELD, {}).get("phase") == "import_failed":
        bill = source["run"][RECOVERY_FIELD]
    if not isinstance(bill, dict) or not _seconds(bill.get("remaining_seconds")) or bill["remaining_seconds"] <= 0:
        raise ValueError("delivery recovery requires remaining source budget")
    token = _Deadline(bill["remaining_seconds"], cancellation_token)
    claim = dict(version="seeded-tpe-delivery-recovery-v1", phase="preparing", run_id=child_id,
                 source_run_id=source_id, training_performed=False, recovery_authorized=False)
    claimed = {**child, "run": {**child["run"], RECOVERY_FIELD: claim}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        token.raise_if_requested("seeded_delivery_recovery_claim")
        repository._upsert_run(connection, claimed["run"])
    def proof():
        return inspect_delivery_recovery_source(repository, root, source_id, cancellation_token=token)
    observed = proof()
    numerical_source = observed.get("numerical_source_run_id", source_id)
    def settle(result, *, success=False):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, [*authorities[:-1], claimed])
            _publish(root / child_id / "seeded-tpe-delivery-recovery.json",
                     dict(authorities=[*authorities[:-1], claimed], terminal=result))
            if success:
                token.raise_if_requested("seeded_delivery_recovery_before_commit")
            repository._upsert_run(connection, {**claimed["run"], RECOVERY_FIELD: result})
    def accounting(elapsed):
        return dict(source=observed, numerical_source_run_id=numerical_source,
                    preparation_elapsed_seconds=elapsed, charged_seconds=observed["charged_seconds"] + elapsed,
                    remaining_seconds=max(0., observed["remaining_seconds"] - elapsed),
                    reserved_epochs=observed["reserved_epochs"])
    try:
        source_compiled, cost, carried = _numerical(source["order"], root, numerical_source, observed["reserved_epochs"], token)
        target = prepare_seeded_tpe_order(child["order"], root / child_id, child_id)
        target["context"].cancellation_token = token
        imported = import_seeded_search(source_compiled, target, expected_cost=cost, cancellation_token=token,
                                        inherited_replay_reserved_epochs=carried)
        if proof() != observed:
            raise ValueError("delivery source changed during import")
        token.raise_if_requested("seeded_delivery_recovery_commit")
        elapsed = token.elapsed()
        if elapsed >= token.seconds:
            raise TimeoutError("seeded delivery import budget exhausted")
        result = {**claim, "phase": "delivery_ready", **accounting(elapsed), "cost": cost, "import": imported,
                  "journal_sha256": cost["search_sha256"]}
        settle(result, success=True)
        return result
    except Exception as error:
        try:
            settle({**claim, "phase": "import_failed", **accounting(token.elapsed()),
                    "error_type": type(error).__name__})
        except Exception as settlement_error:
            error.seeded_delivery_import_settlement_error = str(settlement_error)[:1000]
        raise


@reuse_seeded_import_evidence
def inspect_seeded_delivery_recovery(repository, jobs_root, run_id, *, cancellation_token=None,
                                     _delivery_claim=None, _publication_claim=None, _closed_status=None):
    """Read-only proof of import, failed ancestors and inherited cumulative cost."""
    root = Path(jobs_root).absolute()
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before["run"]
    source_id = run["source_job_id"]
    authorities = capture_seeded_retry_chain(repository, root, source_id, run_id,
        cancellation_token=cancellation_token, _closed_status=_closed_status)
    saved = run.get(RECOVERY_FIELD)
    allowed = {RECOVERY_FIELD}
    if _delivery_claim is not None:
        allowed |= {DELIVERY_FIELD, EXPORT_SETTLEMENT_FIELD}
        if run.get(DELIVERY_FIELD) != _delivery_claim:
            raise ValueError("delivery recovery claim differs")
    if _publication_claim is not None:
        allowed |= {PUBLICATION_FIELD, PUBLICATION_SETTLEMENT_FIELD}
        absent = _publication_claim.get("phase") == "preclaim_stopped"
        if (PUBLICATION_FIELD in run if absent else run.get(PUBLICATION_FIELD) != _publication_claim):
            raise ValueError("delivery recovery publication claim differs")
    if (authorities[-1] != before or {k for k in run if k.startswith("tpe_")} - allowed
            or not isinstance(saved, dict) or saved.get("phase") != "delivery_ready"):
        raise ValueError("delivery recovery has incompatible execution state")
    path = root / run_id / "seeded-tpe-delivery-recovery.json"
    raw = _read(path)
    receipt = _decode(raw)
    if (not isinstance(receipt, dict) or set(receipt) != {"authorities", "terminal"}
            or receipt["terminal"] != saved or not isinstance(receipt["authorities"], list)
            or len(receipt["authorities"]) != len(authorities)
            or receipt["authorities"][:-1] != authorities[:-1]):
        raise ValueError("delivery recovery receipt differs")
    claim = receipt["authorities"][-1]
    original_run = run
    if _closed_status is not None:
        entry = _decode(_read(root / run_id / "seeded-tpe-delivery-failure-completion/entry.json"))
        if _closed_status != "failed" or _final(entry) != run:
            raise ValueError("closed inherited delivery differs from completion intent")
        original_run = entry["before_run"]
    expected_claim = dict(version="seeded-tpe-delivery-recovery-v1", phase="preparing", run_id=run_id,
                          source_run_id=source_id, training_performed=False, recovery_authorized=False)
    if (not isinstance(claim, dict) or not isinstance(claim.get("run"), dict)
            or claim.get("order") != before["order"] or claim["run"].get(RECOVERY_FIELD) != expected_claim
            or {k: v for k, v in claim["run"].items() if k != RECOVERY_FIELD} != {
                k: v for k, v in original_run.items() if not k.startswith("tpe_")}):
        raise ValueError("delivery recovery owner identity differs")
    observed = inspect_delivery_recovery_source(repository, root, source_id, cancellation_token=cancellation_token)
    numerical_source = observed.get("numerical_source_run_id", source_id)
    source, source_cost, _ = _numerical(before["order"], root, numerical_source, observed["reserved_epochs"], cancellation_token)
    target, target_cost, _ = _numerical(before["order"], root, run_id, observed["reserved_epochs"], cancellation_token)
    elapsed = saved.get("preparation_elapsed_seconds")
    expected = {**expected_claim, "phase": "delivery_ready", "source": observed, "cost": source_cost,
                "numerical_source_run_id": numerical_source,
                "import": saved.get("import"), "preparation_elapsed_seconds": elapsed,
                "charged_seconds": observed["charged_seconds"] + elapsed if _seconds(elapsed) else None,
                "remaining_seconds": max(0., observed["remaining_seconds"] - elapsed) if _seconds(elapsed) else None,
                "reserved_epochs": observed["reserved_epochs"], "journal_sha256": source_cost["search_sha256"]}
    imported = saved.get("import")
    if (not _seconds(elapsed) or elapsed >= observed["remaining_seconds"] or saved != expected
            or source_cost != target_cost or not isinstance(imported, dict)
            or imported.get("source_run_id") != numerical_source or imported.get("target_run_id") != run_id
            or imported.get("search_sha256") != source_cost["search_sha256"]
            or imported.get("identity") != open_seeded_search(target)._storage.identity
            or imported.get("import_verified") is not True
            or not math.isclose(saved["charged_seconds"] + saved["remaining_seconds"], source["timeout_seconds"], abs_tol=1e-9)):
        raise ValueError("delivery recovery numerical progress or cumulative budget differs")
    if (inspect_delivery_recovery_source(repository, root, source_id, cancellation_token=cancellation_token) != observed
            or _read(path) != raw or capture_seeded_retry_chain(repository, root, source_id, run_id,
            cancellation_token=cancellation_token, _closed_status=_closed_status) != authorities):
        raise ValueError("delivery recovery evidence changed during inspection")
    return copy.deepcopy(saved)
