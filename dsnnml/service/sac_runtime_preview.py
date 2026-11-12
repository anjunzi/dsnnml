"""Bounded spawn-startup observation, not a resource reservation or future guarantee."""

import multiprocessing
import threading

_SLOT = threading.BoundedSemaphore(1)


def _probe(connection):
    try:
        import numpy as np
        import onnx  # noqa: F401 -- same Windows native import order as SAC execution
        import torch

        connection.send({"device": "cpu", "torch_version": str(torch.__version__),
                         "numpy_version": np.__version__, "torch_threads": torch.get_num_threads()})
    finally:
        connection.close()


def probe_sac_spawn_runtime():
    if not _SLOT.acquire(blocking=False):
        raise ValueError("SAC runtime probe is busy")
    try:
        return _spawn_runtime()
    finally:
        _SLOT.release()


def _spawn_runtime():
    """Use inherited environment, not numerical preview's OMP/MKL overrides.

    Import only; no model, optimizer, device probing, training or dataset access.
    Spawn matches the default node start method but is not that future node.
    Execution must recheck the recorded identity before any update.
    """
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_probe, args=(sender,), daemon=True)
    started = False
    try:
        process.start()
        started = True
        sender.close()
        if not receiver.poll(30):
            raise ValueError("SAC runtime probe timed out")
        result = receiver.recv()
        process.join(timeout=2)
        if process.is_alive() or process.exitcode != 0:
            raise ValueError("SAC runtime probe did not complete")
        return result
    finally:
        sender.close()
        receiver.close()
        if started:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            if not process.is_alive():
                process.close()


def validate_sac_runtime(parent, current):
    """Exact existing kernel identity rule, with no automatic thread changes."""
    keys = {"device", "torch_version", "numpy_version", "torch_threads"}
    for value in (parent, current):
        if (not isinstance(value, dict) or set(value) != keys or value["device"] != "cpu"
                or type(value["torch_threads"]) is not int or not 1 <= value["torch_threads"] <= 256
                or any(not isinstance(value[k], str) or not value[k] for k in ("torch_version", "numpy_version"))):
            raise ValueError("invalid SAC runtime identity")
    if parent != current:
        raise ValueError("SAC parent and prospective node runtime differ")


def supports_sac_spawn_preview(manager):
    """Only the unmodified default thread-manager/node-spawn configuration."""
    from dsnnml.service.node_executor_policy import PROCESS_CAPABLE_COMPONENTS, NodeExecutorPolicy
    from dsnnml.service.runner import DefaultJobRunner

    runner = manager._runner
    if (type(runner) is not DefaultJobRunner or manager._execution_mode != "thread"
            or not runner._enable_node_processes or type(runner._executor_policy) is not NodeExecutorPolicy):
        return False
    policy = runner._executor_policy
    return not policy.node_overrides and policy.process_components == PROCESS_CAPABLE_COMPONENTS
