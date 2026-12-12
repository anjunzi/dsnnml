"""Test-owned file failures inside ordinary production node supervision."""

import json
import os
from functools import partial
from pathlib import Path

from dsnnml._paths import plain_path
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner


def _run(context, control):
    import torch

    spec = json.loads(Path(control).read_text(encoding="utf-8"))
    original, step = os.replace, torch.optim.Adam.step
    workspace = context.runtime.local_workspace()

    def replace(source, destination, *args, **kwargs):
        target = plain_path(destination)
        owned = workspace in target.parents
        checkpoint = owned and target.parent.name == "in_progress" and target.name.endswith("-resume.json")
        if checkpoint and spec.get("mode") == "batch":
            manifest = json.loads(Path(source).read_text(encoding="utf-8"))
            if (manifest["completed_epoch"], manifest.get("completed_batches", 0)) == (
                    spec.get("epoch", 0), spec.get("batches", 1)):
                original(source, destination, *args, **kwargs)
                # Some epoch trainers intentionally tolerate ordinary I/O errors.
                # Explicit fatal injection exercises their supervised failure path.
                error = AssertionError if spec.get("fatal") else OSError
                raise error(spec["message"])
        if owned and spec.get("mode") == "native" and target.name in spec["names"]:
            raise OSError(spec["message"])
        return original(source, destination, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("completed delivery recovery attempted an optimizer update")

    os.replace = replace
    if spec.get("forbid_updates"):
        torch.optim.Adam.step = forbidden
    try:
        return build_production_node_runner(context.component).run(context)
    finally:
        os.replace, torch.optim.Adam.step = original, step


def _registry(component, control):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_run, control=control)))
    return registry


def runner(control):
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, control=str(control))))
    return DefaultJobRunner(execution_backends=backends)


def configure(control, **spec):
    control.write_text(json.dumps(spec), encoding="utf-8")
