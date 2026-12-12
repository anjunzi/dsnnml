"""Opt-in cross-role filesystem protection; no algorithm imports or replacement."""
import json
import os
from contextlib import contextmanager
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_FIELD_ROLE_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "field-role-fault.json").read_text())
    workspace = Path(settings["workspace"]).resolve()
    paths = {Path(value).resolve() for value in settings["paths"]}
    for path in (workspace, *paths):
        path.relative_to(root)
    assert len(paths) == 2 and settings["phase"] in {"preparation", "evaluation"}
    opener, replace = Path.open, os.replace
    published, first, fired = [], [], []

    def replace_file(source, destination, *args, **kwargs):
        result = replace(source, destination, *args, **kwargs)
        target = Path(destination).resolve()
        if target.suffix == ".onnx" and workspace in target.parents:
            if not published and settings["phase"] == "evaluation":
                with opener(root / "field-role-published.json", "x") as evidence:
                    json.dump(dict(path=str(target)), evidence)
            published.append(target)
        return result

    @contextmanager
    def observed_stream(stream, path):
        with stream:
            yield stream
        if not first:
            first.append(path)
        elif path != first[0] and not fired:
            with opener(first[0].parent / ".maintainer-store.json", "x") as marker:
                marker.write('{"contract":"unverifiable-synthetic-storage"}')
            fired.append(1)
            with opener(root / "field-role-observed.json", "x") as evidence:
                json.dump(dict(phase=settings["phase"], first=str(first[0]), second=str(path)), evidence)

    def open_file(path, *args, **kwargs):
        stream = opener(path, *args, **kwargs)
        mode = args[0] if args else kwargs.get("mode", "r")
        active = settings["phase"] == "preparation" or bool(published)
        if active and not fired and path.resolve() in paths and "r" in mode:
            return observed_stream(stream, path.resolve())
        return stream

    Path.open, os.replace = open_file, replace_file


_install()
