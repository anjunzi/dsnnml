"""Private post-commit I/O failure in the actual frozen temporal child."""
import json
import os
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_CNN_TEMPORAL_SOURCE_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "cnn-temporal-source-fault.json").read_text())
    workspace = Path(settings["workspace"]).resolve()
    workspace.relative_to(root)
    progress = workspace / "cnn_temporal_training"
    replace = os.replace
    fired = []

    def commit(source, destination, *args, **kwargs):
        target = Path(destination)
        result = replace(source, destination, *args, **kwargs)
        if not fired and target.parent == progress and target.name.endswith("-resume.json"):
            manifest = json.loads(target.read_text())
            if (manifest["completed_epoch"], manifest.get("completed_batches", 0)) == (
                    settings["epoch"], settings["batches"]):
                fired.append(True)
                with (root / "cnn-temporal-source-observed.json").open("x") as stream:
                    json.dump(dict(workspace=str(workspace), manifest=manifest), stream)
                raise OSError("synthetic frozen temporal progress saved")
        return result

    os.replace = commit


_install()
