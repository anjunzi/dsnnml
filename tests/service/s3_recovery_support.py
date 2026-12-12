"""Runtime-only helpers shared by S3 tests and explicit MinIO acceptance.

No pytest or collected test modules: isolated installed runtimes can execute
the same bounded HTTP observer and synthetic supervised-node fault.
"""

import json
import os
import time
from functools import partial

from dsnnml._paths import plain_path
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import build_production_node_runner


def terminal(api, job_id):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        response = api.get(f"/jobs/{job_id}")
        assert response.status_code == 200
        result = response.json()
        if result["status"] in ("succeeded", "failed", "canceled"):
            return result
        time.sleep(.05)
    raise AssertionError("synthetic S3 Run did not terminate")


def _exit_after_epoch(context, *, epoch=1):
    original = os.replace

    def replace(source, destination, *args, **kwargs):
        result = original(source, destination, *args, **kwargs)
        target = plain_path(destination)
        if target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
            if json.loads(target.read_text("utf-8"))["completed_epoch"] == epoch:
                os._exit(75)  # Only this synthetic, supervised node process.
        return result

    os.replace = replace
    try:
        return build_production_node_runner(context.component).run(context)
    finally:
        os.replace = original


def epoch_exit_registry(component, *, epoch=1):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_exit_after_epoch, epoch=epoch)))
    return registry
