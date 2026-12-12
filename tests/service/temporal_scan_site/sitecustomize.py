"""File-system fault only, confined to one synthetic observation directory."""
import json
import os
from pathlib import Path


def install(root):
    root = Path(root).resolve()
    settings = json.loads((root / "scan-fault.json").read_text())
    target = Path(settings["directory"]).resolve()
    target.relative_to(root)
    audit_paths = {Path(p).resolve() for p in settings["audit_paths"]}
    for path in audit_paths:
        path.relative_to(root)
    opener, scan = Path.open, os.scandir
    scans, fired = [], []

    def audit(operation, path):
        if fired and settings["protect"]:
            with opener(root / "scan-extra-access.jsonl", "a") as stream:
                stream.write(json.dumps(dict(operation=operation, path=str(path))) + "\n")

    def trigger():
        if not fired:
            if settings["protect"]:
                with opener(target / ".maintainer-store.json", "x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            fired.append(True)
            with opener(root / "scan-observed.json", "x") as stream:
                json.dump(dict(directory=str(target), scan=len(scans), window=settings["window"]), stream)

    class ObservedScan:
        def __init__(self, iterator):
            self.iterator = iterator

        def __enter__(self):
            self.iterator.__enter__()
            if settings["window"] == "enter":
                trigger()
            return self

        def __iter__(self):
            return self

        def __next__(self):
            audit("advance_directory", target)
            entry = next(self.iterator)
            if settings["window"] == "entry":
                trigger()
            return entry

        def __exit__(self, *args):
            result = self.iterator.__exit__(*args)
            if settings["window"] in {"close", "close_error"}:
                trigger()
                if settings["window"] == "close_error":
                    raise OSError("synthetic directory close failure")
            return result

    def scandir(path):
        if isinstance(path, (str, bytes, os.PathLike)) and Path(path).resolve() == target:
            audit("open_directory", target)
            iterator = scan(path)
            scans.append(True)
            if len(scans) == settings["scan"]:
                return ObservedScan(iterator)
            return iterator
        return scan(path)

    def open_file(path, *args, **kwargs):
        if path.resolve() in audit_paths:
            audit("open_file", path)
        return opener(path, *args, **kwargs)

    os.scandir, Path.open = scandir, open_file
    return scan, opener


if os.environ.get("DSNNML_TEST_TEMPORAL_SCAN_ROOT"):
    install(os.environ["DSNNML_TEST_TEMPORAL_SCAN_ROOT"])
