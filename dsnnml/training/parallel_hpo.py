"""Bounded spawned evaluation of trusted, finite local candidates.

No HTTP admission or durable recovery. Callbacks must be importable, construct
fresh training state, honor their own CPU budget, and never spawn descendants.
Every evaluation gets a fresh process; no global RNG state crosses candidates.
"""

import copy
import json
import math
import multiprocessing
import os
import pickle
import time
from multiprocessing.connection import wait

from dsnnml.training.hpo import HPOResult, Trial, _objective_values, _pareto_front


def _evaluate(connection, objective, params, directions, progress_enabled, parent_pid):
    sequence = 0
    def progress():
        nonlocal sequence
        sequence += 1
        if sequence > 4096:
            raise ValueError("candidate progress notification budget exceeded")
        connection.send_bytes(json.dumps({"progress": sequence}).encode("utf-8"))
        if connection.recv_bytes(32) != str(sequence).encode("ascii"):
            raise ValueError("invalid parent progress acknowledgement")
    try:
        from dsnnml.service.process_tree import (
            arm_parent_death_containment,
            isolate_current_process_group,
        )

        isolate_current_process_group()
        arm_parent_death_containment(parent_pid)
        parent = multiprocessing.parent_process()
        ready = wait([connection, parent.sentinel])
        if parent.sentinel in ready or connection.recv_bytes(8) != b"start":
            raise RuntimeError("parallel parent lost before contained start")
        value = objective(params, progress) if progress_enabled else objective(params)
        values = _objective_values(value, directions)
        record = {"values": values}
    except BaseException as exc:
        record = {"error": type(exc).__name__ + ": " + str(exc)[:256]}
    try:
        connection.send_bytes(json.dumps(record, allow_nan=False).encode("utf-8"))
    finally:
        connection.close()


def _request_stop(process, stop):
    try:
        stop()
    except OSError:
        # Windows can reject TerminateProcess while a closed Job or the child
        # itself is already exiting. Use the existing bounded reap allowance;
        # an error alone is never evidence that the owned process has stopped.
        process.join(timeout=2)
        if process.is_alive() or type(process.exitcode) is not int:
            raise


def _release(process, connection):
    connection.close()
    job = getattr(process, "_parallel_job", None)
    if job is not None:
        from dsnnml.service.process_tree import close_windows_job

        close_windows_job(job)
        process._parallel_job = None
    if process.pid is not None:
        if process.is_alive():
            _request_stop(process, process.terminate)
        process.join(timeout=2)
        if process.is_alive():
            _request_stop(process, process.kill)
            process.join(timeout=2)
        if process.is_alive():
            raise RuntimeError("owned candidate process could not be reaped")
        if type(process.exitcode) is not int:
            raise RuntimeError("owned candidate process exit was not observed")
    receipt = {"pid": process.pid, "exitcode": process.exitcode} if process.pid is not None else None
    process.close()
    return receipt


def _release_all(active):
    """Attempt every owned cleanup even when one OS handle fails."""
    errors, receipts = [], []
    for reader, (process, index) in list(active.items()):
        try:
            receipt = _release(process, reader)
            if receipt is not None:
                receipts.append({"candidate": index, **receipt})
        except Exception as exc:
            errors.append(exc)
        else:
            del active[reader]
    if errors:
        raise RuntimeError("one or more owned candidate cleanups failed") from errors[0]
    return receipts


def evaluate_parallel_candidates(objective, candidates, *, directions, max_workers, timeout_seconds,
                                 check_cancelled=None, before_start=None, record_result=None, record_progress=None,
                                 record_cleanup=None):
    """Evaluate <=16 candidates with 1..2 concurrent fresh spawn processes.

    Results retain input order, independent of completion order. Any exception,
    invalid evidence, cancellation or deadline rejects the ENTIRE result and
    reaps owned workers; no winner is returned from partial evidence. Timeout
    includes spawn/import overhead but cleanup may take additional seconds.
    Params/seeds and epoch budgets are explicit caller responsibilities.
    Optional parent-only hooks receive zero-based candidate indexes. before_start
    completes before spawning (reserve durable budget here); record_result gets
    a detached list of validated objective values (persist verified evidence
    here). Hooks run serially in the caller, are not pickled, and may raise to
    abort all remaining work. Reservations are not refunded on spawn failure.
    No durable journal or retry semantics are supplied by this function itself.
    With record_progress(index), objective receives a second callable argument.
    Calling it pauses that worker until the parent's recorder succeeds and the
    deadline/cancellation check passes. At most 4096 notifications per candidate.
    record_cleanup receives handle-observed exit receipts only after every owned
    worker has been reaped. It is not called if any cleanup fails.
    """
    if not isinstance(candidates, (list, tuple)) or not 1 <= len(candidates) <= 16:
        raise ValueError("parallel candidates must contain 1..16 dictionaries")
    if any(not isinstance(item, dict) for item in candidates) or not callable(objective):
        raise ValueError("parallel evaluation requires callable and dictionaries")
    if any(hook is not None and not callable(hook)
           for hook in (check_cancelled, before_start, record_result, record_progress, record_cleanup)):
        raise ValueError("parallel lifecycle hooks must be callable or None")
    if type(max_workers) is not int or not 1 <= max_workers <= 2:
        raise ValueError("max_workers must be an integer in [1,2]")
    if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 3600):
        raise ValueError("timeout_seconds must be finite and in (0,3600]")
    if (not isinstance(directions, (list, tuple)) or not 1 <= len(directions) <= 8
            or any(value not in ("minimize", "maximize") for value in directions)):
        raise ValueError("directions must contain 1..8 minimize/maximize values")
    directions = list(directions)
    # Pickle is only trusted local IPC, never an external artifact format.
    try:
        encoded = pickle.dumps((objective, candidates))
    except (TypeError, AttributeError, pickle.PickleError) as exc:
        raise ValueError("parallel objective and candidates must be spawn serializable") from exc
    if len(encoded) > 1024 * 1024:
        raise ValueError("parallel candidate payload exceeds 1MiB")
    owned = copy.deepcopy(candidates)
    deadline = time.monotonic() + timeout_seconds
    context = multiprocessing.get_context("spawn")
    active, values, submitted = {}, {}, 0
    progress_sequences = {}
    exit_receipts = []

    def check():
        if check_cancelled is not None:
            check_cancelled()
        if time.monotonic() >= deadline:
            raise TimeoutError("parallel search deadline exceeded")

    try:
        while submitted < len(owned) or active:
            check()
            while submitted < len(owned) and len(active) < max_workers:
                check()
                if before_start is not None:
                    before_start(submitted)
                # Durable reservations may take time or observe cancellation.
                # Never start a worker after the deadline just to use a reservation.
                check()
                reader, writer = context.Pipe(duplex=True)
                process = context.Process(target=_evaluate,
                    args=(writer, objective, owned[submitted], directions, record_progress is not None, os.getpid()))
                active[reader] = (process, submitted)
                try:
                    process.start()
                    if os.name == "nt":
                        from dsnnml.service.process_tree import create_windows_job

                        job, error = create_windows_job(process)
                        process._parallel_job = job
                        if job is None:
                            raise RuntimeError("parallel parent-death containment failed: " + error)
                    check()
                    reader.send_bytes(b"start")
                finally:
                    writer.close()
                submitted += 1
            ready = wait(list(active), timeout=min(.05, max(0., deadline - time.monotonic())))
            for reader in ready:
                check()
                process, index = active[reader]
                try:
                    record = json.loads(reader.recv_bytes(4096))
                except (OSError, EOFError, ValueError) as exc:
                    raise ValueError("candidate exited without valid evidence") from exc
                if isinstance(record, dict) and set(record) == {"progress"}:
                    sequence = record["progress"]
                    if (record_progress is None or type(sequence) is not int
                            or sequence != progress_sequences.get(index, 0) + 1 or sequence > 4096):
                        raise ValueError("invalid candidate progress sequence")
                    record_progress(index)
                    check()
                    progress_sequences[index] = sequence
                    reader.send_bytes(str(sequence).encode("ascii"))
                    continue
                if not isinstance(record, dict) or set(record) != {"values"}:
                    detail = record.get("error", "invalid response") if isinstance(record, dict) else "invalid response"
                    raise ValueError("candidate failed; partial search evidence rejected: " + str(detail)[:300])
                values[index] = _objective_values(record["values"], directions)
                # Evidence observers may read worker-owned files. Stop and reap
                # that writer before invoking them, not after the callback.
                receipt = _release(process, reader)
                exit_receipts.append({"candidate": index, **receipt})
                del active[reader]
                if record_result is not None:
                    record_result(index, list(values[index]))
                check()
        check()
    finally:
        exit_receipts.extend(_release_all(active))
        if record_cleanup is not None:
            record_cleanup(copy.deepcopy(exit_receipts))
    trials = [Trial(copy.deepcopy(params), values[index]) for index, params in enumerate(owned)]
    result = HPOResult(trials=trials, directions=directions)
    if len(directions) > 1:
        result.pareto_front = _pareto_front(trials, directions)
    else:
        best = min(trials, key=lambda trial: trial.values[0] if directions[0] == "minimize" else -trial.values[0])
        result.best_params, result.best_value = copy.deepcopy(best.params), best.values[0]
    return result
