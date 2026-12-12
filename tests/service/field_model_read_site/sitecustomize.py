"""Private post-publication filesystem protection, without algorithm replacement."""
import json
import os
from contextlib import contextmanager
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_FIELD_MODEL_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "field-model-fault.json").read_text())
    workspace = Path(settings["workspace"]).resolve()
    protected = Path(settings["protected"]).resolve() if settings["protected"] else None
    data_path = Path(settings["data"]).resolve() if settings.get("data") else None
    for path in (workspace, *([protected] if protected else []), *([data_path] if data_path else [])):
        path.relative_to(root)
    phase = settings["phase"]
    assert phase in {"publish", "candidate_close", "data_close"}
    opener, replace = Path.open, os.replace
    published, fired, candidate_read = [], [], []

    def protect(trigger):
        with opener(protected.parent / ".maintainer-store.json", "x") as marker:
            marker.write('{"contract":"unverifiable-synthetic-storage"}')
        fired.append(1)
        with opener(root / "field-model-observed.json", "x") as evidence:
            json.dump(dict(trigger=str(trigger), protected=str(protected)), evidence)

    def replace_file(source, destination, *args, **kwargs):
        nonlocal protected
        result = replace(source, destination, *args, **kwargs)
        target = Path(destination).resolve()
        if target.suffix == ".onnx" and workspace in target.parents and not published:
            published.append(target)
            with opener(root / "field-model-published.json", "x") as evidence:
                json.dump(dict(path=str(target)), evidence)
            if protected is None:
                protected = target
            if phase == "publish":
                protect(target)
        return result

    @contextmanager
    def observed_stream(stream, path):
        with stream:
            yield stream
        if path == published[0]:
            candidate_read.append(path)
        if not fired and (phase == "candidate_close" or path == data_path):
            protect(path)

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if fired and path.resolve() == protected and "r" in mode:
            with opener(root / "protected-file-opens.jsonl", "a") as evidence:
                evidence.write(json.dumps(dict(file=str(path))) + "\n")
        stream = opener(path, *args, **kwargs)
        watched = published and (path.resolve() == published[0]
                                or (phase == "data_close" and candidate_read and path.resolve() == data_path))
        if watched and not fired and "r" in mode:
            return observed_stream(stream, path.resolve())
        return stream

    Path.open, os.replace = open_file, replace_file


_install()
