"""Internal pinned CNN checkpoint transfer; never grants retry permission."""

from pathlib import Path

from dsnnml._paths import io_path
from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.cnn_search_resume import import_candidate
from dsnnml.service.tpe_cnn_evidence import cnn_candidate, cnn_progress


def import_tpe_checkpoint(identity, event, source, target, *, expected):
    """Import into an empty owned candidate, reusing strict numerical validation.

    Callers must separately establish stopped source authority, cumulative budget
    reservation and single dispatch. Failure leaves the target for inspection;
    it must not be silently reused or treated as an execution permit.
    """
    if not isinstance(expected, dict):
        raise ValueError("TPE import requires a pinned source checkpoint")
    if source.runtime is None or target.runtime is None:
        raise ValueError("TPE import requires owned runtime contexts")
    source_root = Path(source.runtime.local_workspace()).absolute()
    target_root = Path(target.runtime.local_workspace()).absolute()
    if source_root == target_root or source_root.parent == target_root.parent:
        raise ValueError("TPE import requires distinct source and target attempts")
    source_candidate = cnn_candidate(identity, event, source, source_root.parent)
    target_candidate = cnn_candidate(identity, event, target, target_root.parent)
    if (source_candidate != target_candidate or source.envelope != target.envelope):
        raise ValueError("TPE import source and target candidate contracts differ")
    if not io_path(target_root).is_dir() or any(io_path(target_root).iterdir()):
        raise ValueError("TPE import target must be an empty owned candidate")
    token = target.cancellation_token or CancellationToken()
    token.raise_if_requested("tpe_checkpoint_import_before_validation")
    evidence = cnn_progress(identity, event, source, source_root.parent, expected=expected)
    token.raise_if_requested("tpe_checkpoint_import_before_copy")
    record = {"trial": event["number"] + 1, "parameters": source_candidate["parameters"],
              "checkpoint_pointer": evidence["checkpoint"]}
    import_candidate(source_root.parent, record, target, token, require_completed=False)
    imported = cnn_progress(identity, event, target, target_root.parent, expected=evidence["checkpoint"])
    token.raise_if_requested("tpe_checkpoint_import_after_validation")
    if cnn_progress(identity, event, source, source_root.parent, expected=evidence["checkpoint"]) != evidence:
        raise ValueError("TPE import source evidence changed")
    if imported != evidence:
        raise ValueError("TPE import numerical evidence differs from source")
    return {"checkpoint": imported["checkpoint"], "candidate": imported["candidate"],
            "progress": imported["progress"], "import_verified": True,
            "recovery_authorized": False}
