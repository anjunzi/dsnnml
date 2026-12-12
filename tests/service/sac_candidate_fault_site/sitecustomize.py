"""Synthetic SAC candidate file faults; retain the production node supervisor."""
import json
import os
from pathlib import Path


def _install():
    raw = os.environ.get("DSNNML_TEST_SAC_CANDIDATE_FAULT")
    if not raw:
        return
    settings = json.loads(raw)
    root = Path(settings["root"]).resolve()
    workspace = Path(settings["workspace"]).resolve()
    control = Path(settings["control"]).resolve()
    workspace.relative_to(root)
    control.relative_to(root)
    spec = json.loads(control.read_text())
    original = os.replace

    def replace(source, destination, *args, **kwargs):
        target = Path(destination).resolve()
        owned = workspace in target.parents
        if (owned and spec.get("mode") == "batch" and target.parent.name == "in_progress"
                and target.name.endswith("-resume.json")):
            manifest = json.loads(Path(source).read_text())
            if (manifest["completed_epoch"], manifest.get("completed_batches", 0)) == (0, 1):
                original(source, destination, *args, **kwargs)
                raise OSError(spec["message"])
        if owned and spec.get("mode") == "native" and target.name in spec["names"]:
            raise OSError(spec["message"])
        return original(source, destination, *args, **kwargs)

    os.replace = replace
    if spec.get("forbid_updates"):
        import onnx  # noqa: F401 -- retain native import order before torch
        import torch

        def forbidden(*args, **kwargs):
            raise AssertionError("completed candidate delivery recovery attempted an optimizer update")

        torch.optim.Adam.step = forbidden
    with (root / ("sac-fault-" + workspace.name + ".json")).open("x") as stream:
        json.dump(spec, stream)


_install()
