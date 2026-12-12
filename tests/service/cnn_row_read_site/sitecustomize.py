"""Private CNN row-evidence fault after the actual candidate ONNX read."""
import json
import os
from contextlib import contextmanager
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_CNN_ROW_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "cnn-row-fault.json").read_text())
    workspace, training, trigger = (Path(settings[key]).resolve() for key in ("workspace", "training", "trigger"))
    for path in (workspace, training, trigger):
        path.relative_to(root)
    opener = Path.open
    model_reads, training_reads, fired = [], [], []

    @contextmanager
    def observed_stream(stream, path):
        with stream:
            yield stream
        if path.suffix == ".onnx" and workspace in path.parents:
            model_reads.append(path)
        elif path == training and model_reads:
            training_reads.append(path)
        elif path == trigger and training_reads and not fired:
            with opener(training.parent / ".maintainer-store.json", "x") as marker:
                marker.write('{"contract":"unverifiable-synthetic-storage"}')
            fired.append(1)
            with opener(root / "cnn-row-observed.json", "x") as evidence:
                json.dump(dict(model=str(model_reads[0]), training=str(training),
                               training_read_closes=len(training_reads), trigger=str(trigger)), evidence)

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        resolved = path.resolve()
        if fired and resolved == training and "r" in mode:
            with opener(root / "protected-file-opens.jsonl", "a") as evidence:
                evidence.write(json.dumps(dict(file=str(path))) + "\n")
        stream = opener(path, *args, **kwargs)
        watched = (resolved.suffix == ".onnx" and workspace in resolved.parents
                   or (model_reads and resolved in {training, trigger}))
        if not fired and watched and "r" in mode:
            return observed_stream(stream, resolved)
        return stream

    Path.open = open_file


_install()
