"""Test-owned filesystem fault inside a genuinely supervised node process."""
import json
import os
from functools import partial
from pathlib import Path

from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner


def _run(context, fault_file, after_ewc_commit=False):
    original = os.replace

    def replace(source, destination, *args, **kwargs):
        target = Path(destination)
        if target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
            manifest = json.loads(Path(source).read_text("utf-8"))
            enabled = int(Path(fault_file).read_text("ascii"))
            if after_ewc_commit and enabled == 1:
                # Preserve the actual atomic checkpoint before reporting an
                # owned filesystem failure, without forging process evidence.
                result = original(source, destination, *args, **kwargs)
                import torch
                payload = torch.load(target.parent / manifest["checkpoint_file"],
                                     map_location="cpu", weights_only=True)
                if "ewc_state" in payload:
                    raise OSError("injected EWC completed progress failure")
                return result
            if not after_ewc_commit and manifest["completed_epoch"] == enabled:
                raise OSError("injected checkpoint pointer storage outage")
        return original(source, destination, *args, **kwargs)

    os.replace = replace
    try:
        return build_production_node_runner(context.component).run(context)
    finally:
        os.replace = original


def _registry(component, fault_file, after_ewc_commit=False):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_run, fault_file=fault_file,
                                                           after_ewc_commit=after_ewc_commit)))
    return registry


def supervised_storage_fault_runner(fault_file, *, after_ewc_commit=False):
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, fault_file=str(fault_file),
                                                        after_ewc_commit=after_ewc_commit)))
    return DefaultJobRunner(execution_backends=backends)
