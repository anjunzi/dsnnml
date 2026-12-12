"""Private native-publication filesystem failure in a test-owned worker."""
import json
import os
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_TEMPORAL_PROGRESS_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    original = os.replace

    def replace(source, destination, *args, **kwargs):
        path = Path(destination).resolve()
        if path.name == "model.pt" and root in path.parents:
            with (root / "native-publish-fault.json").open("x") as stream:
                json.dump(dict(destination=str(path)), stream)
            raise OSError("synthetic native publication storage failure")
        return original(source, destination, *args, **kwargs)

    os.replace = replace


_install()
