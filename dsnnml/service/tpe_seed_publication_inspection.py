"""Read-only publication proof; no ledger creation, training or Run success."""

import hashlib
from pathlib import Path

from dsnnml._paths import io_path, plain_path
from dsnnml.service.cnn_execution import _sha256
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_publication import _node_result, _targets
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_export_settlement import settle_seeded_export
from dsnnml.service.tpe_seed_settlement import EXPORT_SETTLEMENT_FIELD, PUBLICATION_FIELD


def load_published_seeded_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Validate a committed local publication using a read-only repository.

    Current contract remains a running first retry. This does not replace owned
    publication stop evidence, final success admission or external release policy.
    """
    return _inspect_seeded_publication(repository, jobs_root, run_id, cancellation_token=cancellation_token)


def _inspect_seeded_publication(repository, jobs_root, run_id, *, cancellation_token=None, uncommitted=False):
    """Internal receipt proof; uncommitted results are accounting evidence only."""
    if type(uncommitted) is not bool:
        raise ValueError("seeded publication inspection mode must be boolean")
    before = repository.get_run_with_order(run_id)
    if not isinstance(before, dict):
        raise ValueError("seeded published Run missing")
    claim = before["run"].get(PUBLICATION_FIELD)
    if not isinstance(claim, dict) or claim.get("phase") != ("publishing" if uncommitted else "published"):
        raise ValueError("seeded publication inspection requires matching commit state")
    root = Path(jobs_root).absolute() / run_id
    raw = _read(root / "seeded-tpe-publication.json")
    publication = _decode(raw)
    bill = before["run"].get(EXPORT_SETTLEMENT_FIELD)
    if (not isinstance(publication, dict) or publication.get("phase") != "published"
            or not isinstance(bill, dict) or bill.get("phase") != "exported"
            or bill.get("terminal_phase") != "exported" or bill.get("settlement_performed") is not True):
        raise ValueError("seeded loading requires committed published receipt and export")
    expected_claim = dict(version="seeded-tpe-publication-v1", phase="publishing", run_id=run_id,
        source_bill_sha256=hashlib.sha256(_bytes(bill)).hexdigest(), run_success_authorized=False)
    if claim != (expected_claim if uncommitted else publication):
        raise ValueError("seeded publication receipt commit state differs")
    def records():
        return capture_seeded_retry_chain(repository, root.parent, before["run"]["source_job_id"], run_id,
                                       cancellation_token=cancellation_token, _contract=SEEDED_CONTRACT)
    authorities = records()
    if authorities[-1] != before:
        raise ValueError("seeded publication authority changed")
    elapsed = publication.get("publication_elapsed_seconds")
    if (not _seconds(elapsed) or not _seconds(bill.get("remaining_seconds"))
            or elapsed >= bill["remaining_seconds"] or _decode(raw) != publication):
        raise ValueError("seeded publication receipt or elapsed time differs")
    artifacts = publication.get("artifacts")
    expected = dict(version="seeded-tpe-publication-v1", phase="published", run_id=run_id,
        source_bill_sha256=hashlib.sha256(_bytes(bill)).hexdigest(), run_success_authorized=False,
        publication_elapsed_seconds=elapsed, charged_seconds=bill["charged_seconds"] + elapsed,
        remaining_seconds=max(0., bill["remaining_seconds"] - elapsed), reserved_epochs=bill["reserved_epochs"], artifacts=artifacts)
    if _bytes(expected) != _bytes(publication):
        raise ValueError("seeded publication binding or cumulative budget differs")
    compiled = prepare_seeded_tpe_order(before["order"], root, run_id)
    context = compiled["context"]
    context.cancellation_token = cancellation_token
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    def verify_source():
        reserved = _decode(_read(root / "seeded-tpe-export-reserved.json"))
        if settle_seeded_export(repository, request, before["order"], reserved, cancellation_token=cancellation_token,
                                _publication_claim=claim, _read_only=True) != bill:
            raise ValueError("seeded publication export source changed")
    result = _inspect_published_files(root, bill, publication, context, verify_source)
    if records() != authorities or _read(root / "seeded-tpe-publication.json") != raw:
        raise ValueError("seeded publication changed during inspection")
    return result



def _inspect_published_files(root, bill, publication, context, verify_source):
    """Shared fixed-file proof; callers own authority, receipt and source proof."""
    artifacts = publication.get("artifacts")
    targets = _targets(root)
    all_targets = {**targets, "root_card": root / "card.json"}
    if not isinstance(artifacts, dict) or set(artifacts) != set(all_targets):
        raise ValueError("seeded publication artifact manifest incomplete")
    def verify_files():
        for name, path in all_targets.items():
            if (plain_path(io_path(path).resolve(strict=True)) != path
                    or not io_path(path).is_file() or io_path(path).stat().st_size > 1024 ** 3
                    or artifacts[name] != dict(path=path.relative_to(root).as_posix(), sha256=_sha256(path, context))):
                raise ValueError("seeded published artifact bytes or path changed")
    verify_files()
    verify_source()
    sources = {name: root / value["path"] for name, value in bill["artifacts"].items()}
    card = _decode(_read(sources["base_card"]))
    card["artifacts"].update(onnx_step_model=str(targets["model"]), checkpoint=str(targets["checkpoint"]),
                              report=str(targets["report"]))
    if (any(artifacts[name]["sha256"] != bill["artifacts"][name]["sha256"] for name in ("model", "checkpoint", "report"))
            or _decode(_read(targets["base_card"])) != card or _decode(_read(root / "card.json")) != card):
        raise ValueError("seeded publication content differs from settled export")
    result = _node_result(context, root, card)
    verify_files()
    return result

