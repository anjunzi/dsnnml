"""Private filesystem transition after a candidate and its parent ONNX were read."""
import json
import os
from contextlib import contextmanager
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_JOINT_ASSESSMENT_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "joint-assessment-fault.json").read_text())
    workspace, parent, protected = [Path(settings[k]).resolve() for k in ("workspace", "parent", "protected")]
    for path in (workspace, parent, protected):
        path.relative_to(root)
    candidate_model = workspace / "onnx/blackbox_step.onnx"
    parent_model = parent / "onnx/blackbox_step.onnx"
    opener, absolute = Path.open, Path.absolute
    candidate_read, parent_read, fired = [], [], []

    def record(name, value):
        with opener(root / name, "a") as stream:
            stream.write(json.dumps(value) + "\n")

    @contextmanager
    def observed_stream(stream, path):
        with stream:
            yield stream
        if path == candidate_model:
            candidate_read.append(1)
        elif path == parent_model and candidate_read:
            parent_read.append(1)

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if fired and path.parent == protected and "r" in mode and not path.name.startswith("."):
            record("protected-file-opens.jsonl", dict(file=str(path)))
        stream = opener(path, *args, **kwargs)
        if not fired and path in {candidate_model, parent_model} and "r" in mode:
            return observed_stream(stream, path)
        return stream

    def absolute_path(path):
        result = absolute(path)
        # This transition is tied to real filesystem observations, not an
        # algorithm callback, stack inspection or the Nth internal reader call.
        if result == workspace and candidate_read and parent_read and not fired:
            fired.append(1)
            with opener(protected / ".maintainer-store.json", "x") as stream:
                stream.write('{"contract":"unverifiable-synthetic-storage"}')
            record("joint-assessment-observed.jsonl", dict(workspace=str(workspace), protected=str(protected)))
        return result

    Path.open, Path.absolute = open_file, absolute_path


_install()
