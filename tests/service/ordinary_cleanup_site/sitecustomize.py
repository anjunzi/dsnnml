"""External file boundary fault for an ordinary synthetic Field execution."""
import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_ORDINARY_CLEANUP_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "ordinary-cleanup-fault.json").read_text())
    workspace = Path(settings["workspace"]).resolve()
    workspace.relative_to(root)
    progress = workspace / "checkpoints/in_progress"
    phase = settings["phase"]
    assert phase in {"metadata_close", "manifest_close", "normal"}
    opener, unlink, connect = Path.open, Path.unlink, sqlite3.connect
    protected, published = [], []

    def evidence(kind, path):
        with opener(root / "ordinary-cleanup-access.jsonl", "a") as stream:
            stream.write(json.dumps(dict(kind=kind, path=str(path))) + "\n")

    def protect():
        with opener(progress / ".maintainer-store.json", "x") as marker:
            marker.write('{"contract":"unverifiable-synthetic-storage"}')
        protected.append(progress)
        with opener(root / "ordinary-cleanup-protected.json", "x") as stream:
            json.dump(dict(phase=phase, progress=str(progress)), stream)

    @contextmanager
    def publication(stream):
        with stream:
            yield stream
        before = {}
        for path in progress.iterdir():
            if path.suffix in {".json", ".pt"}:
                with opener(path, "rb") as original:
                    before[str(path)] = hashlib.sha256(original.read()).hexdigest()
        assert len(before) == 2
        published.append(progress)
        with opener(root / "ordinary-cleanup-observed.json", "x") as stream:
            json.dump(dict(workspace=str(workspace), before=before), stream)
        if phase == "metadata_close":
            protect()

    @contextmanager
    def manifest_read(stream):
        with stream:
            yield stream
        protect()

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if protected and path.parent == progress and path.name != ".maintainer-store.json" and "r" in mode:
            evidence("read", path)
        stream = opener(path, *args, **kwargs)
        if path == workspace / "inference_metadata.json" and mode == "xb":
            return publication(stream)
        if (published and not protected and phase == "manifest_close" and path.parent == progress
                and path.name.endswith("-resume.json") and "r" in mode):
            return manifest_read(stream)
        return stream

    def unlink_file(path, *args, **kwargs):
        if protected and progress in path.parents:
            evidence("unlink", path)
            raise OSError("synthetic protected deletion refused by safety tripwire")
        return unlink(path, *args, **kwargs)

    def connect_database(*args, **kwargs):
        connection = connect(*args, **kwargs)

        def observe(statement):
            if protected and "DELETE FROM EPOCH_CHECKPOINTS" in statement.upper():
                evidence("index_delete", "own synthetic index")

        connection.set_trace_callback(observe)
        return connection

    Path.open, Path.unlink, sqlite3.connect = open_file, unlink_file, connect_database


_install()
