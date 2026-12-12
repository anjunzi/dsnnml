"""Selected real file-close fault, confined to one synthetic retry fixture."""
import json
import os
import zipfile
from contextlib import contextmanager
from pathlib import Path


def install(root):
    root = Path(root).resolve()
    settings = json.loads((root / "projection-read-fault.json").read_text())
    trigger = Path(settings["trigger"]).resolve()
    dataset = Path(settings["dataset"]).resolve()
    audit_paths = {Path(p).resolve() for p in settings["audit_paths"]}
    for path in (trigger, dataset, *audit_paths):
        path.relative_to(root)
    opener, fired, matching_reads = Path.open, [], []
    selected = settings["selected"]
    dataset_closed = []

    def record_close(closed):
        matching_reads.append(True)
        if len(matching_reads) == settings["occurrence"] and not fired:
            if settings["protect"]:
                with opener(trigger.parent / ".maintainer-store.json", "x") as marker:
                    marker.write('{"contract":"unverifiable-synthetic-storage"}')
            fired.append(True)
            with opener(root / "projection-read-observed.json", "x") as evidence:
                json.dump(dict(trigger=str(trigger), stream_closed=closed,
                               selected=selected, occurrence=len(matching_reads)), evidence)

    if selected in {"after_dataset_reference", "dataset_zip"}:
        close = zipfile.ZipFile.close

        def close_dataset(archive):
            watch = archive.fp is not None and archive.filename and Path(archive.filename).resolve() == dataset
            close(archive)
            if watch:
                dataset_closed.append(True)
                if selected == "dataset_zip":
                    record_close(archive.fp is None)

        zipfile.ZipFile.close = close_dataset

    @contextmanager
    def observed(stream):
        sizes = []

        class Reader:
            def read(self, size=-1):
                sizes.append(size)
                return stream.read(size)

        with stream:
            yield Reader()
        if selected == "payload" and 128 * 1024 * 1024 + 1 not in sizes:
            return
        if selected == "dataset" and 64 * 1024 * 1024 + 1 not in sizes:
            return
        if selected.endswith("reference") and sizes != [1024 * 1024, 1024 * 1024]:
            return
        if selected == "after_dataset_reference":
            if not dataset_closed:
                return
            dataset_closed.clear()
        if selected != "dataset_zip":
            record_close(stream.closed)

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        resolved = path.resolve()
        if fired and settings["protect"] and resolved in audit_paths:
            with opener(root / "projection-extra-opens.jsonl", "a") as evidence:
                evidence.write(json.dumps(dict(path=str(resolved), mode=mode)) + "\n")
        stream = opener(path, *args, **kwargs)
        return observed(stream) if resolved == trigger and "r" in mode and not fired else stream

    Path.open = open_file
    return opener


if os.environ.get("DSNNML_TEST_TEMPORAL_PROJECTION_ROOT"):
    install(os.environ["DSNNML_TEST_TEMPORAL_PROJECTION_ROOT"])
