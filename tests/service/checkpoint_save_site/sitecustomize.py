"""Private filesystem fault; never mutate protected synthetic progress."""
import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_CHECKPOINT_SAVE_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "checkpoint-save-fault.json").read_text())
    workspace = Path(settings["workspace"]).resolve()
    workspace.relative_to(root)
    progress_name = settings.get("progress_name", "in_progress")
    assert progress_name in {"in_progress", "field_candidate_in_progress", "cnn_temporal_training", "modal_in_progress"}
    if progress_name == "modal_in_progress":
        progress = workspace / "modal/in_progress"
    else:
        progress = (workspace / progress_name if progress_name == "cnn_temporal_training"
                    else workspace / "checkpoints" / progress_name)
    phase = settings["phase"]
    assert phase in {"payload_close", "payload_published", "manifest_close", "prune_scan", "normal",
                     "training_finished", "training_finished_normal"}
    opener, replace, unlink, connect = Path.open, os.replace, Path.unlink, sqlite3.connect
    iterdir = Path.iterdir
    protected, observed = [], []

    def evidence(kind, path):
        with opener(root / "checkpoint-save-access.jsonl", "a") as stream:
            stream.write(json.dumps(dict(kind=kind, path=str(path))) + "\n")

    def protect():
        before = {}
        for path in iterdir(progress):
            if path.is_file():
                with opener(path, "rb") as stream:
                    before[str(path)] = hashlib.sha256(stream.read()).hexdigest()
        assert before
        if phase not in {"normal", "training_finished_normal"}:
            with opener(progress / ".maintainer-store.json", "x") as marker:
                marker.write('{"contract":"unverifiable-synthetic-storage"}')
            protected.append(progress)
        observed.append(progress)
        with opener(root / "checkpoint-save-observed.json", "x") as stream:
            json.dump(dict(before=before, workspace=str(workspace)), stream)

    @contextmanager
    def temporary_write(stream):
        with stream:
            yield stream
        protect()

    class ObservedLog:
        def __init__(self, stream):
            self.stream, self.finished = stream, False

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def write(self, value):
            result = self.stream.write(value)
            self.finished = json.loads(value).get("event") == "run_end"
            return result

        def flush(self):
            result = self.stream.flush()
            if self.finished and not observed:
                protect()
            return result

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if protected and path.parent == progress and path.name != ".maintainer-store.json":
            evidence("open:" + mode, path)
            raise OSError("synthetic protected open blocked")
        stream = opener(path, *args, **kwargs)
        if (phase in {"training_finished", "training_finished_normal"}
                and path == workspace / "events.jsonl" and mode in {"w", "a"}):
            return ObservedLog(stream)
        payload_write = phase == "payload_close" and path.name.endswith(".pt.tmp") and mode == "wb"
        manifest_write = phase == "manifest_close" and "-resume.json." in path.name and path.suffix == ".tmp" and mode == "w"
        if not protected and path.parent == progress and (payload_write or manifest_write):
            return temporary_write(stream)
        return stream

    def replace_file(source, destination, *args, **kwargs):
        if protected and Path(destination).parent == progress:
            evidence("replace", destination)
            raise OSError("synthetic protected replacement blocked")
        result = replace(source, destination, *args, **kwargs)
        if (not protected and phase == "payload_published" and Path(destination).parent == progress
                and Path(destination).suffix == ".pt"):
            protect()
        return result

    def unlink_file(path, *args, **kwargs):
        if protected and progress in path.parents:
            evidence("unlink", path)
            raise OSError("synthetic protected deletion blocked")
        return unlink(path, *args, **kwargs)

    def connect_database(*args, **kwargs):
        connection = connect(*args, **kwargs)

        def observe(statement):
            sql = statement.upper()
            if protected and ("DELETE FROM EPOCH_CHECKPOINTS" in sql or "INSERT INTO EPOCH_CHECKPOINTS" in sql):
                evidence("index_write", "own synthetic index")

        connection.set_trace_callback(observe)
        return connection

    def scan_directory(path):
        entries = list(iterdir(path))
        if (not observed and phase in {"prune_scan", "normal"} and path == progress
                and sum(entry.suffix == ".pt" for entry in entries) == 2):
            protect()
        return iter(entries)

    Path.open, os.replace, Path.unlink, sqlite3.connect = open_file, replace_file, unlink_file, connect_database
    Path.iterdir = scan_directory


_install()
