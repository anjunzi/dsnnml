"""Independent read-only proof of root publication; never repairs or closes Run."""

import copy
import hashlib
import re
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader
from dsnnml.service.tpe_seed_publication_inspection import _inspect_published_files
from dsnnml.service.tpe_seed_root_export_settlement import (
    ROOT_EXPORT_SETTLEMENT_FIELD,
    settle_root_export,
)
from dsnnml.service.tpe_seed_root_publication import ROOT_PUBLICATION_FIELD


def load_published_seeded_root_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Read a committed local root publication, not a final success admission.

    Observation uses a bounded clock without granting new execution credit.
    Full numerical export proof is required even when receipt hashes match.
    """
    return _inspect_root_publication(repository, jobs_root, run_id, cancellation_token=cancellation_token)


def _inspect_root_publication(repository, jobs_root, run_id, *, cancellation_token=None, uncommitted=False,
                              _verify_source=None):
    """Internal uncommitted proof is accounting evidence, never admission.

    A containing settlement may supply its record fence when it already performs
    full export proofs before and after these file reads. Public readers always
    use the independent full proof; this callback is not a persisted permit.
    """
    if type(uncommitted) is not bool:
        raise ValueError("root publication inspection mode must be boolean")
    if _verify_source is not None and not callable(_verify_source):
        raise ValueError("root publication source verifier must be callable")
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_publication_inspection_start")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root publication inspection requires safe Run id")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    if not isinstance(before, dict):
        raise ValueError("root published Run missing")
    from dsnnml.service.tpe_seed_root_publication_settlement import (
        ROOT_PUBLICATION_SETTLEMENT_FIELD,
        settle_root_publication,
    )

    if ROOT_PUBLICATION_SETTLEMENT_FIELD in before["run"]:
        if _verify_source is not None:
            raise ValueError("nested source fence requires an already separated settlement")
        settle_root_publication(repository, jobs_root, run_id, cancellation_token=token, read_only=True)
        frozen = {**before, "run": {k: v for k, v in before["run"].items() if k != ROOT_PUBLICATION_SETTLEMENT_FIELD}}
        reader = _FrozenCompletionReader(repository, [before], [frozen], token)
        return _inspect_root_publication(reader, jobs_root, run_id, cancellation_token=token, uncommitted=uncommitted)
    publication = before["run"].get(ROOT_PUBLICATION_FIELD)
    bill = before["run"].get(ROOT_EXPORT_SETTLEMENT_FIELD)
    if (not isinstance(publication, dict) or publication.get("phase") != ("publishing" if uncommitted else "published")
            or not isinstance(bill, dict) or bill.get("phase") != "exported"
            or bill.get("terminal_phase") != "exported" or bill.get("settlement_performed") is not True):
        raise ValueError("root publication inspection requires committed published export")
    root = Path(jobs_root).absolute() / run_id
    receipt = root / "seeded-tpe-root-publication.json"
    raw = _read(receipt)
    if uncommitted:
        claim = dict(version="seeded-tpe-root-publication-v1", phase="publishing", run_id=run_id,
                     source_bill_sha256=hashlib.sha256(_bytes(bill)).hexdigest(), run_success_authorized=False)
        if _bytes(publication) != _bytes(claim):
            raise ValueError("root publication uncommitted claim differs")
        publication = _decode(raw)
        if not isinstance(publication, dict):
            raise ValueError("root publication receipt must be an object")
    elapsed = publication.get("publication_elapsed_seconds")
    if (not _seconds(elapsed) or not _seconds(bill.get("remaining_seconds"))
            or not 0 < bill["remaining_seconds"] <= 3600 or elapsed >= bill["remaining_seconds"]):
        raise ValueError("root publication time budget differs")
    token.seconds = min(token.seconds, bill["remaining_seconds"] - elapsed)
    token.raise_if_requested("root_publication_inspection_budget")
    expected = dict(version="seeded-tpe-root-publication-v1", phase="published", run_id=run_id,
        source_bill_sha256=hashlib.sha256(_bytes(bill)).hexdigest(), run_success_authorized=False,
        publication_elapsed_seconds=elapsed, charged_seconds=bill["charged_seconds"] + elapsed,
        remaining_seconds=max(0., bill["remaining_seconds"] - elapsed), reserved_epochs=bill["reserved_epochs"],
        artifacts=publication.get("artifacts"))
    if _bytes(publication) != _bytes(expected):
        raise ValueError("root publication binding or cumulative budget differs")
    if _bytes(_decode(raw)) != _bytes(publication):
        raise ValueError("root publication receipt commit state differs")
    frozen = {**before, "run": {k: v for k, v in before["run"].items() if k != ROOT_PUBLICATION_FIELD}}
    reader = _FrozenCompletionReader(repository, [before], [frozen], token)

    def verify_source():
        actual = settle_root_export(reader, jobs_root, run_id, cancellation_token=token, read_only=True)
        if _bytes(actual) != _bytes(bill):
            raise ValueError("root publication export source changed")

    context = prepare_seeded_tpe_order(before["order"], root, run_id)["context"]
    context.cancellation_token = token
    result = _inspect_published_files(root, bill, publication, context,
                                      verify_source if _verify_source is None else _verify_source)
    if reader.get_run_with_order(run_id) != frozen or _read(receipt) != raw:
        raise ValueError("root publication changed during inspection")
    token.raise_if_requested("root_publication_inspection_return")
    return result
