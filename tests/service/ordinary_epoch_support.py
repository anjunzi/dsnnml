"""Shared real checkpoint gate for owned service-exit acceptance."""

import json
import os
from functools import partial
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import torch

from dsnnml._paths import plain_path
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import build_production_node_runner
from tests.service.owned_process_support import _await


def _epoch_node(context, root):
    root = Path(root)
    original = os.replace

    def replace(source, destination, *args, **kwargs):
        result = original(source, destination, *args, **kwargs)
        target = plain_path(destination)
        if target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
            manifest = json.loads(target.read_text("utf-8"))
            if manifest["completed_epoch"] == 1:
                if context.runtime.device.startswith("cuda"):
                    torch.cuda.synchronize(context.runtime.device)
                with (root / "node.pending").open("x") as stream:
                    json.dump(dict(pid=os.getpid(), parent=os.getppid(), run_id=context.runtime.run_id), stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                original(root / "node.pending", root / "node.json")
                assert _await(lambda: (root / "release-node").exists(), 25)
                raise RuntimeError("owned epoch gate released; do not train past the interruption")
        return result

    os.replace = replace
    try:
        return build_production_node_runner(context.component).run(context)
    finally:
        os.replace = original


def _epoch_registry(component, root):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_epoch_node, root=root)))
    return registry
