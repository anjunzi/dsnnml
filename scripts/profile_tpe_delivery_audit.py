"""Profile an existing synthetic TPE delivery without training or export.

Developer diagnostic, not a public API or an authorization mechanism. Run with
``python -m scripts.profile_tpe_delivery_audit --help`` in the project environment.
Only use service-owned local synthetic fixtures; elapsed time includes profiling.
"""

import argparse
import collections
import cProfile
import io
import json
import pstats
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


def measure(operation, execution, torch):
    """Observe one audit; restore all process-local instrumentation on failure."""
    counts = collections.Counter()
    original = execution.execute_cnn_field

    def forbidden(*args, **kwargs):
        raise AssertionError("audit diagnostic must not train, save or export")

    def counted(context, *args, **kwargs):
        if kwargs.get("_inspect_progress") is None and not kwargs.get("_selection_only"):
            raise AssertionError("audit diagnostic requires a numerical inspection route")
        key = (context.runtime.run_id, str(context.runtime.local_workspace()),
               str(kwargs.get("_inspect_progress")), bool(kwargs.get("_selection_only")))
        counts[key] += 1
        return original(context, *args, **kwargs)

    profile = cProfile.Profile()
    with ExitStack() as stack:
        stack.enter_context(patch.object(execution, "execute_cnn_field", counted))
        for owner, name in ((torch.optim.Adam, "step"), (torch.optim.SGD, "step"),
                            (torch.onnx, "export"), (torch, "save")):
            stack.enter_context(patch.object(owner, name, forbidden))
        start = time.monotonic()
        profile.enable()
        try:
            operation()
        finally:
            profile.disable()
        elapsed = time.monotonic() - start
    output = io.StringIO()
    stats = pstats.Stats(profile, stream=output).strip_dirs()
    stats.sort_stats("tottime").print_stats(15)
    stats.sort_stats("cumulative").print_stats(25)
    stats.print_callers("get_run_with_order|_snapshot|inspect_seeded_root_result")
    return {"elapsed_seconds": elapsed, "numerical_calls": sum(counts.values()),
            "distinct_validations": len(counts),
            "counts": [{"run_id": key[0], "workspace": key[1], "progress": key[2],
                        "selection": key[3], "calls": value}
                       for key, value in sorted(counts.items())]}, output.getvalue()


def inspect_publication_source(repository, request, record, *, multi):
    """Measure publication's read-only proof with its actual ancestry callbacks.

    No claim, staging, receipt, deadline reset or transaction is performed.
    This is a diagnostic observation, never permission to publish.
    """
    from dsnnml.service.tpe_delivery_audit import authorities_are_guarded
    from dsnnml.service.tpe_publication import (
        _check_authorities,
        _publication_authorities,
        _source_bill,
        _verify_source_bill,
    )

    authorities = _publication_authorities(repository, record, _multi=multi)

    class Token:
        def raise_if_requested(self, point):
            if (point not in {"tpe_delivery_audit_snapshot", "tpe_delivery_lineage", "tpe_delivery_lineage_recheck"}
                    and not authorities_are_guarded(repository, authorities)):
                _check_authorities(repository, authorities)

    _check_authorities(repository, authorities)
    _verify_source_bill(repository, request, record["order"], _source_bill(record["run"]),
                        cancellation_token=Token(), _multi=multi)
    _check_authorities(repository, authorities)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs-root", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=("export", "recovery", "publication", "completed", "finalization", "prepared", "publication-source"), required=True)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--max-numerical-calls", type=int,
                        help="Optional diagnostic ceiling; exceeding it exits 2, not a service rejection.")
    args = parser.parse_args(argv)
    if args.max_numerical_calls is not None and args.max_numerical_calls < 0:
        parser.error("--max-numerical-calls must be nonnegative")

    import optuna
    import torch

    from dsnnml.service import cnn_execution
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.tpe_completion import (
        inspect_closed_multi_finalization_failure,
        load_completed_multi_tpe_run,
        load_completed_tpe_run,
    )
    from dsnnml.service.tpe_delivery_recovery import load_multi_delivery_execution_prepared
    from dsnnml.service.tpe_delivery_recovery_supervision import (
        inspect_multi_recovery_export_settlement,
        inspect_recovery_export_settlement,
    )
    from dsnnml.service.tpe_export_supervision import (
        inspect_export_settlement,
        inspect_multi_export_settlement,
    )
    from dsnnml.service.tpe_order_contract import (
        CONTRACT,
        MULTI_CONTRACT,
        prepare_multi_tpe_order,
        prepare_tpe_order,
    )
    from dsnnml.service.tpe_publication import (
        load_published_multi_tpe_delivery,
        load_published_tpe_delivery,
    )

    jobs = Path(args.jobs_root).absolute()
    repository = ReadOnlyRunRepository(jobs / "control_plane.sqlite3")
    record = repository.get_run_with_order(args.run_id)
    if record is None:
        raise ValueError("diagnostic Run does not exist")
    contract = record.get("run", {}).get("internal_execution_contract")
    if contract not in {CONTRACT, MULTI_CONTRACT}:
        raise ValueError("diagnostic requires a single-objective or multi-objective TPE execution contract")
    multi = contract == MULTI_CONTRACT
    if args.mode in {"finalization", "prepared"} and not multi:
        raise ValueError("diagnostic requires multi-objective execution contract")
    context = (prepare_multi_tpe_order if multi else prepare_tpe_order)(
        record["order"], jobs / args.run_id, args.run_id)["context"]
    request = NodeExecutionRequest(f"{args.run_id}:{context.stage_id}:{context.node_id}",
                                   context.envelope, context.runtime)

    def inspect():
        if args.mode == "publication-source":
            inspect_publication_source(repository, request, record, multi=multi)
        elif args.mode == "export":
            (inspect_multi_export_settlement if multi else inspect_export_settlement)(repository, request, record["order"])
        elif args.mode == "recovery":
            (inspect_multi_recovery_export_settlement if multi else inspect_recovery_export_settlement)(
                repository, request, record["order"])
        elif args.mode == "publication":
            (load_published_multi_tpe_delivery if multi else load_published_tpe_delivery)(repository, jobs, args.run_id)
        elif args.mode == "finalization":
            inspect_closed_multi_finalization_failure(repository, jobs, args.run_id)
        elif args.mode == "prepared":
            load_multi_delivery_execution_prepared(repository, jobs, record["run"]["source_job_id"], args.run_id)
        else:
            (load_completed_multi_tpe_run if multi else load_completed_tpe_run)(repository, jobs, args.run_id)

    verbosity = optuna.logging.get_verbosity()
    try:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        if args.warmup:
            measure(inspect, cnn_execution, torch)
        report, profile = measure(inspect, cnn_execution, torch)
    finally:
        optuna.logging.set_verbosity(verbosity)
    print(json.dumps({"mode": args.mode, "contract": contract, **report}, ensure_ascii=False))
    print(profile)
    return 2 if (args.max_numerical_calls is not None
                 and report["numerical_calls"] > args.max_numerical_calls) else 0


if __name__ == "__main__":
    raise SystemExit(main())
