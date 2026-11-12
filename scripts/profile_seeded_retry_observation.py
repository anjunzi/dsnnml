"""Read-only repeated closed-source proof diagnostic; never registers a Run.

An optional synchronous scope tests a reuse hypothesis; it is not an admission
authorization or a successful HTTP test. The normal 45-second ceiling remains.
"""

import argparse
import json
import time
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs-root", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--share-scope", action="store_true")
    args = parser.parse_args(argv)
    import optuna

    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.tpe_cnn_execution import _Deadline
    from dsnnml.service.tpe_delivery_audit import audit_scope
    from dsnnml.service.tpe_seed_delivery_failure import inspect_seeded_delivery_failure

    root = Path(args.jobs_root).absolute()
    repository = ReadOnlyRunRepository(root / "control_plane.sqlite3")
    before = repository.get_run_with_order(args.run_id)
    if before is None or before["run"].get("status") != "failed":
        raise ValueError("diagnostic requires an existing failed delivery source")
    elapsed = []

    def observe():
        token = _Deadline(45, None)
        previous = None
        for _ in range(2):
            started = time.monotonic()
            result = inspect_seeded_delivery_failure(repository, root, args.run_id,
                                                    cancellation_token=token, _closed=True)
            elapsed.append(time.monotonic() - started)
            if previous is not None and result != previous:
                raise ValueError("closed source changed between observations")
            previous = result
        token.raise_if_requested("diagnostic_after_both_proofs")

    verbosity = optuna.logging.get_verbosity()
    error = None
    started = time.monotonic()
    try:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        (audit_scope(observe) if args.share_scope else observe)()
    except TimeoutError as exc:
        error = str(exc)
    finally:
        optuna.logging.set_verbosity(verbosity)
    if repository.get_run_with_order(args.run_id) != before:
        raise ValueError("diagnostic source authority changed")
    print(json.dumps({"shared_scope": args.share_scope, "elapsed_seconds": time.monotonic() - started,
                      "completed_proof_seconds": elapsed, "timeout": error,
                      "scope": "two read-only proofs; excludes data probe and registration"}))
    return 2 if error is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
