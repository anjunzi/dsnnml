"""One fresh root invocation; no admission, retry or generic lifecycle writes."""

import os
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_seed_root_completion import complete_seeded_root_run
from dsnnml.service.tpe_seed_root_delivery import reserve_seeded_root_delivery
from dsnnml.service.tpe_seed_root_delivery_failure import close_seeded_root_delivery_failure
from dsnnml.service.tpe_seed_root_execution import _registered_root, execute_owned_seeded_root
from dsnnml.service.tpe_seed_root_export_supervision import execute_owned_root_export
from dsnnml.service.tpe_seed_root_failure import (
    close_seeded_root_training_cancellation,
    close_seeded_root_training_failure,
    close_seeded_root_training_interruption,
)
from dsnnml.service.tpe_seed_root_publication_supervision import execute_owned_root_publication


def execute_seeded_root_lifecycle(repository, jobs_root, run_id, *, cancellation_token=None):
    """Train, export, publish and finalize once; preserve the original exception.

    Proven training failures close automatically. Later-stage owners retain
    their own evidence and settlement behavior; no blanket failed status write.
    Closed/consumed roots must use dedicated inspection, never this dispatcher.
    """
    _registered_root(repository, jobs_root, run_id)
    root = Path(jobs_root).absolute() / run_id
    if any(p.name.startswith(("tpe", "seeded-tpe")) for p in root.iterdir()):
        raise ValueError("seeded root lifecycle opportunity already consumed")
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("seeded_root_lifecycle_entry")
    try:
        execute_owned_seeded_root(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    except Exception as error:
        try:
            terminal_path = root / "tpe/root-terminal.json"
            if not os.path.lexists(terminal_path):
                closed = close_seeded_root_training_interruption(repository, jobs_root, run_id,
                    error=(str(error) or type(error).__name__)[:1024])
            else:
                terminal = _decode(_read(terminal_path))
                phase = terminal.get("phase") if isinstance(terminal, dict) else None
                reason = (str(error) or type(error).__name__)[:1024]
                if phase == "canceled":
                    closed = close_seeded_root_training_cancellation(repository, jobs_root, run_id, reason=reason)
                elif phase == "failed":
                    closed = close_seeded_root_training_failure(repository, jobs_root, run_id, error=reason)
                else:
                    raise ValueError("training exception has no failed/canceled terminal")
            error.seeded_root_closed_run = closed[0]
        except Exception as closing_error:
            error.seeded_root_close_error = str(closing_error)[:1000]
        raise
    reserve_seeded_root_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    try:
        execute_owned_root_export(repository, jobs_root, run_id, cancellation_token=cancellation_token)
        execute_owned_root_publication(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    except Exception as error:
        try:
            closed, _ = close_seeded_root_delivery_failure(repository, jobs_root, run_id,
                error=(str(error) or type(error).__name__)[:1024])
            error.seeded_root_closed_run = closed
        except Exception as closing_error:
            error.seeded_root_close_error = str(closing_error)[:1000]
        raise
    return complete_seeded_root_run(repository, jobs_root, run_id, cancellation_token=cancellation_token)
