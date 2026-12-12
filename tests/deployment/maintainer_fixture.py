"""Test-only PID-1 service; gates actual CNN work after a committed checkpoint."""
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

from dsnnml._paths import plain_path
from dsnnml.service.maintainer_session import MaintainerSession


def gated_node(context, window):
    from dsnnml.service.runner import build_production_node_runner
    replace = os.replace
    root = Path("/jobs")

    def gate(source, destination, *args, **kwargs):
        result = replace(source, destination, *args, **kwargs)
        target = plain_path(destination)
        reached = False
        if window == "epoch" and target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
            reached = json.loads(target.read_text())["completed_epoch"] == 1
        if window == "delivery" and target == context.runtime.local_workspace() / "cnn/cnn_field.pt":
            reached = True
        if reached and (root / "gate-enabled").exists():
            (root / "node.json").write_text(json.dumps(dict(run_id=context.runtime.run_id, pid=os.getpid())))
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                time.sleep(.1)
            raise RuntimeError("test gate expired; never continue source training")
        return result

    os.replace = gate
    try:
        return build_production_node_runner(context.component).run(context)
    finally:
        os.replace = replace


def registry(component, window):
    from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
    result = NodeRunnerRegistry()
    result.register(FunctionNodeRunner(component, partial(gated_node, window=window)))
    return result


def main(pin, mode, window):
    session = MaintainerSession("/jobs", "/maintainer", pin)
    try:
        import uvicorn

        from dsnnml.service.app import create_app
        from dsnnml.service.node_execution_backend import (
            NodeExecutionBackendRegistry,
            NodeProcessExecutionBackend,
        )
        from dsnnml.service.runner import DefaultJobRunner
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(partial(registry, window=window)))
        app = create_app(jobs_dir="/jobs", execution_mode=mode,
                         runner=DefaultJobRunner(execution_backends=backends), maintainer_session=session)
        uvicorn.run(app, host="127.0.0.1", port=8000)
    finally:
        session.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
