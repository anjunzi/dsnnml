"""Successful publication accounting after actual owned process termination."""

import hashlib
import os

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_delivery_audit import audit_scope
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT
from dsnnml.service.tpe_publication import _targets
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_export_settlement import settle_seeded_export
from dsnnml.service.tpe_seed_publication_inspection import _inspect_seeded_publication
from dsnnml.service.tpe_seed_publication_supervision import (
    inspect_seeded_publication_stopped,
    publication_binding,
)
from dsnnml.service.tpe_seed_settlement import (
    EXPORT_SETTLEMENT_FIELD,
    PUBLICATION_FIELD,
    PUBLICATION_SETTLEMENT_FIELD,
)


@audit_scope
def settle_seeded_publication(repository, request, order, bill, *, cancellation_token=None, mode="published",
                              _read_only=False, _closed_status=None):
    """Revalidate explicitly classified publication and persist once; never close Run.

    No fallback from invalid evidence to interruption. Inspection grants no new
    execution budget; absent/uncommitted outputs never authorize success.
    """
    if type(_read_only) is not bool or mode not in {"published", "failed", "canceled", "preclaim_stopped", "interrupted", "uncommitted"}:
        raise ValueError("invalid seeded publication settlement mode")
    if _closed_status is not None and (not _read_only or _closed_status != "failed" or mode != "failed"):
        raise ValueError("closed publication inspection requires read-only committed failure")
    root, binding = publication_binding(request, order, bill)
    initial = repository.get_run_with_order(root.name)
    if not isinstance(initial, dict):
        raise ValueError("seeded publication settlement Run missing")
    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("seeded_publication_settlement")
    def records():
        check()
        return capture_seeded_retry_chain(repository, root.parent, initial["run"]["source_job_id"], root.name,
            cancellation_token=cancellation_token, _contract=SEEDED_CONTRACT, _closed_status=_closed_status)
    before = records()
    current = before[-1]
    if current != initial or current["order"] != order or current["run"].get(EXPORT_SETTLEMENT_FIELD) != bill:
        raise ValueError("seeded publication settlement source changed")
    publication = current["run"].get(PUBLICATION_FIELD)
    stopped = inspect_seeded_publication_stopped(request, order, bill)
    upper = stopped["elapsed_seconds_upper_bound"]
    receipt_path = root / "seeded-tpe-publication.json"
    claim = dict(version="seeded-tpe-publication-v1", phase="publishing", run_id=root.name,
                 source_bill_sha256=binding["source_bill_sha256"], run_success_authorized=False)
    raw, elapsed, artifacts = None, None, {}
    def target_presence():
        paths = [*_targets(root).values(), root / "card.json"]
        for path in paths:
            if path.resolve() != path or (os.path.lexists(path) and not path.is_file()):
                raise ValueError("seeded incomplete publication target redirected or not a file")
        return [path.relative_to(root).as_posix() for path in paths if os.path.lexists(path)]
    targets = target_presence()
    if mode in {"published", "uncommitted"}:
        if (not isinstance(publication, dict) or publication.get("phase") != ("published" if mode == "published" else "publishing")
                or (mode == "uncommitted" and publication != claim)):
            raise ValueError("seeded publication settlement requires matching committed or open state")
        raw = _read(receipt_path)
        terminal = _decode(raw)
        _inspect_seeded_publication(repository, root.parent, root.name, cancellation_token=cancellation_token,
                                    uncommitted=mode == "uncommitted")
        elapsed = terminal["publication_elapsed_seconds"]
        artifacts = terminal["artifacts"]
        if mode == "published" and (upper >= bill["remaining_seconds"] or stopped["timed_out"] or stopped["exitcode"] != 0):
            raise ValueError("seeded published worker exceeded budget or did not stop successfully")
    else:
        if os.path.lexists(receipt_path):
            raise ValueError("seeded incomplete publication cannot contain a published receipt")
        if mode in {"failed", "canceled"}:
            if not isinstance(publication, dict):
                raise ValueError("seeded failed publication record missing")
            elapsed = publication.get("publication_elapsed_seconds")
            expected = {**claim, "phase": mode, "publication_elapsed_seconds": elapsed,
                "charged_seconds": bill["charged_seconds"] + elapsed if _seconds(elapsed) else None,
                "remaining_seconds": max(0., bill["remaining_seconds"] - elapsed) if _seconds(elapsed) else None,
                "reserved_epochs": bill["reserved_epochs"], "error_type": publication.get("error_type"),
                "artifacts_may_exist": publication.get("artifacts_may_exist")}
            if (not _seconds(elapsed) or _bytes(publication) != _bytes(expected)
                    or type(publication["artifacts_may_exist"]) is not bool
                    or not isinstance(publication["error_type"], str) or not publication["error_type"]
                    or len(publication["error_type"]) > 256 or (targets and not publication["artifacts_may_exist"])):
                raise ValueError("seeded failed publication accounting or target state differs")
            claim = publication
        elif mode == "interrupted":
            if publication != claim:
                raise ValueError("seeded interrupted publication requires exact open claim")
        else:
            if PUBLICATION_FIELD in current["run"] or targets:
                raise ValueError("seeded preclaim stop must not have a publication claim or targets")
            claim = {**claim, "phase": "preclaim_stopped"}
        reserved = _decode(_read(root / "seeded-tpe-export-reserved.json"))
        if settle_seeded_export(repository, request, order, reserved, cancellation_token=cancellation_token,
                                _publication_claim=claim, _read_only=True, _closed_status=_closed_status) != bill:
            raise ValueError("seeded incomplete publication export source changed")
    if elapsed is not None and (not _seconds(elapsed) or upper < elapsed):
        raise ValueError("seeded publication internal time exceeds owned observation")
    report = dict(version="seeded-tpe-publication-settlement-v1",
        phase="commit_uncertain" if mode == "uncommitted" else mode, run_id=root.name,
        source_bill_sha256=binding["source_bill_sha256"],
        publication_sha256=hashlib.sha256(raw).hexdigest() if raw is not None else None,
        stopped_receipt_sha256=stopped["receipt_sha256"], publication_seconds_observed=elapsed,
        publication_seconds_upper_bound=upper, charged_seconds=bill["charged_seconds"] + upper,
        remaining_seconds=max(0., bill["remaining_seconds"] - upper), reserved_epochs=bill["reserved_epochs"],
        artifacts=artifacts, settlement_performed=True, run_success_authorized=False)
    if mode != "published":
        report.update(publication_state_sha256=hashlib.sha256(_bytes(publication)).hexdigest(),
                      observed_targets=targets)
    if (records() != before or (os.path.lexists(receipt_path) if raw is None else _read(receipt_path) != raw)
            or target_presence() != targets
            or inspect_seeded_publication_stopped(request, order, bill) != stopped):
        raise ValueError("seeded publication evidence changed during settlement")
    saved = current["run"].get(PUBLICATION_SETTLEMENT_FIELD)
    if PUBLICATION_SETTLEMENT_FIELD in current["run"] and saved != report:
        raise ValueError("seeded publication settlement conflicts with saved accounting")
    if _read_only:
        if saved != report:
            raise ValueError("seeded publication read-only inspection requires saved accounting")
        return report
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, before)
        if saved is None:
            repository._upsert_run(connection, {**current["run"], PUBLICATION_SETTLEMENT_FIELD: report})
        check()
    return report
