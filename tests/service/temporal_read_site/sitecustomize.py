"""Private file-close fault and subsequent protected-read audit; no app imports."""
import json
import os
from contextlib import contextmanager
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_TEMPORAL_READ_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "temporal-read-fault.json").read_text())
    trigger, protected = [Path(settings[k]).resolve() for k in ("trigger", "protected")]
    for path in (trigger, protected):
        path.relative_to(root)
    opener, fired = Path.open, []

    @contextmanager
    def after_close(stream):
        with stream:
            yield stream
        with opener(protected.parent / ".maintainer-store.json", "x") as marker:
            marker.write('{"contract":"unverifiable-synthetic-storage"}')
        fired.append(1)
        with opener(root / "temporal-read-observed.json", "x") as evidence:
            json.dump(dict(trigger=str(trigger), protected=str(protected)), evidence)

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        resolved = path.resolve()
        if fired and resolved == protected and "r" in mode:
            with opener(root / "protected-file-opens.jsonl", "a") as evidence:
                evidence.write(json.dumps(dict(file=str(protected))) + "\n")
        stream = opener(path, *args, **kwargs)
        if not fired and resolved == trigger and "r" in mode:
            return after_close(stream)
        return stream

    Path.open = open_file


_install()
