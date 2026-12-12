"""Private built-in file-close fault; Path.open digest reads remain untouched."""
import builtins
import json
import os
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_LOAD_CLOSE_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "load-close-fault.json").read_text())
    target = Path(settings["target"]).resolve()
    target.relative_to(root)
    assert target.suffix == ".pt" and type(settings["protect"]) is bool
    original, fired = builtins.open, []

    class ObservedFile:
        def __init__(self, stream):
            self.stream, self.read_calls = stream, 0

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def read(self, *args, **kwargs):
            self.read_calls += 1
            return self.stream.read(*args, **kwargs)

        def readinto(self, *args, **kwargs):
            self.read_calls += 1
            return self.stream.readinto(*args, **kwargs)

        def readline(self, *args, **kwargs):
            self.read_calls += 1
            return self.stream.readline(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            if self.stream.closed:
                return
            self.stream.close()
            if not fired:
                if settings["protect"]:
                    with (target.parent / ".maintainer-store.json").open("x") as marker:
                        marker.write('{"contract":"unverifiable-synthetic-storage"}')
                fired.append(1)
                with (root / "load-close-observed.json").open("x") as evidence:
                    json.dump(dict(file=str(target), stream_closed=self.stream.closed,
                                   read_calls=self.read_calls, protected=settings["protect"]), evidence)

    def open_file(file, mode="r", *args, **kwargs):
        matched = (isinstance(file, (str, bytes, os.PathLike))
                   and Path(os.fsdecode(file)).resolve() == target and "r" in mode)
        if matched and fired and settings["protect"]:
            with (root / "protected-file-opens.jsonl").open("a") as evidence:
                evidence.write(json.dumps(dict(file=str(target))) + "\n")
        stream = original(file, mode, *args, **kwargs)
        return ObservedFile(stream) if matched and not fired else stream

    builtins.open = open_file


_install()
