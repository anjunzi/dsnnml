"""Read-only seeded proof diagnostic on existing service-owned synthetic Runs.

No new Run, training, export, settlement or budget changes. Warmup is a separate
read-only observation. Helper bytes count successful tpe_attempt_evidence._read
results, not all filesystem traffic (tree hashing/torch reads are excluded).
"""

import argparse
import collections
import copy
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from scripts.profile_tpe_delivery_audit import measure


def _full_history_read(self, run_id):
    """Pre-6b34l read algorithm, diagnostic-only; no authority checks removed."""
    if self.cancellation_token is not None:
        self.cancellation_token.raise_if_requested("seeded_completed_evidence_read")
    if any(self.repository.get_run_with_order(item["run"]["job_id"]) != item for item in self.actual):
        raise ValueError("seeded completed authority changed during historical proof")
    for item in self.frozen:
        if item["run"]["job_id"] == run_id:
            return copy.deepcopy(item)
    raise ValueError("seeded completed proof requested an unbound Run")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs-root", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=("root-failure", "completed"), required=True)
    parser.add_argument("--max-numerical-calls", type=int)
    parser.add_argument("--root-reservation-mode", choices=("current", "full"), default="current",
                        help="full: diagnostic-only uncached root validation; never skips proof checks")
    parser.add_argument("--import-proof-mode", choices=("current", "full"), default="current",
                        help="full: diagnostic-only uncached import proof; never skips validation")
    parser.add_argument("--history-reader-mode", choices=("current", "full"), default="current",
                        help="full: diagnostic-only pre-6b34l repeated historical reads")
    args = parser.parse_args(argv)
    if args.max_numerical_calls is not None and args.max_numerical_calls < 0:
        parser.error("--max-numerical-calls must be nonnegative")
    if args.import_proof_mode != "current" and args.mode != "completed":
        parser.error("import-proof comparison requires completed mode")

    import optuna
    import torch

    from dsnnml.service import cnn_execution, tpe_attempt_evidence, tpe_seed_root_delivery
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
    from dsnnml.service.tpe_seed_completion import load_completed_seeded_run
    from dsnnml.service.tpe_seed_retry_plan import seeded_search_identity
    from dsnnml.service.tpe_seed_root_delivery_failure import inspect_seeded_root_delivery_failure

    root = Path(args.jobs_root).absolute()
    repository = ReadOnlyRunRepository(root / "control_plane.sqlite3")
    record = repository.get_run_with_order(args.run_id)
    if record is None:
        raise ValueError("diagnostic Run does not exist")
    compiled = prepare_seeded_tpe_order(record["order"], root / args.run_id, args.run_id)
    identity_before = seeded_search_identity(compiled)

    def inspect():
        if args.mode == "root-failure":
            inspect_seeded_root_delivery_failure(repository, root, args.run_id, _closed=True)
        else:
            load_completed_seeded_run(repository, root, args.run_id)

    counts = collections.Counter()
    original = tpe_attempt_evidence._read
    original_repository_read = ReadOnlyRunRepository.get_run_with_order

    def counted(path, *a, **kw):
        value = original(path, *a, **kw)
        counts["proof_helper_reads"] += 1
        counts["proof_helper_bytes"] += len(value)
        return value

    def counted_repository_read(owner, *a, **kw):
        counts["repository_reads"] += 1
        return original_repository_read(owner, *a, **kw)

    verbosity = optuna.logging.get_verbosity()
    try:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        with ExitStack() as experiment:
            if args.history_reader_mode == "full":
                from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader

                experiment.enter_context(patch.object(_FrozenCompletionReader, "get_run_with_order",
                                                      _full_history_read))
            if args.import_proof_mode == "full":
                from dsnnml.service import tpe_seed_delivery_recovery
                from dsnnml.service.tpe_delivery_audit import audit_scope

                cached = tpe_seed_delivery_recovery.inspect_seeded_delivery_recovery
                # Keep the old synchronous operation scope, remove only reuse.
                uncached = audit_scope(cached.__wrapped__)
                for name, module in list(sys.modules.items()):
                    if module is not None and name.startswith("dsnnml."):
                        for attribute, value in list(vars(module).items()):
                            if value is cached:
                                experiment.enter_context(patch.object(module, attribute, uncached))
            if args.root_reservation_mode == "full":
                cached = tpe_seed_root_delivery.load_seeded_root_reservation
                # Remove ONLY the optional reuse wrapper inside this process.
                # The underlying full validator, authority checks and numerical
                # inspections still execute. Source identity is not rewritten.
                for name, module in list(sys.modules.items()):
                    if module is not None and name.startswith("dsnnml."):
                        for attribute, value in list(vars(module).items()):
                            if value is cached:
                                experiment.enter_context(patch.object(module, attribute, cached.__wrapped__))
            warmup, _ = measure(inspect, cnn_execution, torch)
            with ExitStack() as stack:
                # Each read opens its normal fresh read-only SQLite connection;
                # count the base method, not recursive historical adapters.
                stack.enter_context(patch.object(ReadOnlyRunRepository, "get_run_with_order",
                                                counted_repository_read))
                # Instrument imported aliases as well as the defining helper.
                for name, module in list(sys.modules.items()):
                    if module is not None and name.startswith("dsnnml."):
                        for attribute, value in list(vars(module).items()):
                            if value is original:
                                stack.enter_context(patch.object(module, attribute, counted))
                report, profile = measure(inspect, cnn_execution, torch)
    finally:
        optuna.logging.set_verbosity(verbosity)
    if (repository.get_run_with_order(args.run_id) != record
            or seeded_search_identity(compiled) != identity_before):
        raise ValueError("diagnostic authority or search identity changed during measurement")
    print(json.dumps({"mode": args.mode, "run_id": args.run_id,
                      "search_identity": identity_before,
                      "root_reservation_mode": args.root_reservation_mode,
                      "import_proof_mode": args.import_proof_mode,
                      "history_reader_mode": args.history_reader_mode,
                      "warmup_seconds": warmup["elapsed_seconds"],
                      "read_counter_scope": "successful proof helper reads; excludes tree/torch IO",
                      **report, **counts}, ensure_ascii=False))
    print(profile)
    return 2 if (args.max_numerical_calls is not None
                 and report["numerical_calls"] > args.max_numerical_calls) else 0


if __name__ == "__main__":
    raise SystemExit(main())
