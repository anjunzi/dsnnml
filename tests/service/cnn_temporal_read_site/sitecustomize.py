"""Private selected file-close transition in actual CNN temporal retry workers."""
import json
import os
from contextlib import contextmanager
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_CNN_TEMPORAL_READ_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "cnn-temporal-read-fault.json").read_text())
    trigger, protected = [Path(settings[k]).resolve() for k in ("trigger", "protected")]
    audit_paths = {Path(path).resolve() for path in settings.get("audit_paths", [])}
    for path in (trigger, protected, *audit_paths):
        path.relative_to(root)
    assert type(settings["protect"]) is bool
    assert type(settings["trigger_read"]) is int and settings["trigger_read"] > 0
    opener, fired, opened = Path.open, [], []

    @contextmanager
    def after_close(stream):
        with stream:
            yield stream
        if settings["protect"]:
            with opener(protected.parent / ".maintainer-store.json", "x") as marker:
                marker.write('{"contract":"unverifiable-synthetic-storage"}')
        fired.append(True)
        with opener(root / "cnn-temporal-read-observed.json", "x") as evidence:
            json.dump(dict(trigger=str(trigger), protected=str(protected),
                           stream_closed=stream.closed, trigger_read=len(opened)), evidence)

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        resolved = path.resolve()
        if (fired and settings["protect"] and (resolved.parent == protected.parent or resolved in audit_paths)
                and resolved.name != ".maintainer-store.json"):
            with opener(root / "protected-file-opens.jsonl", "a") as evidence:
                evidence.write(json.dumps(dict(file=str(resolved), mode=mode)) + "\n")
        stream = opener(path, *args, **kwargs)
        if resolved == trigger and "r" in mode:
            opened.append(True)
            if not fired and len(opened) == settings["trigger_read"]:
                return after_close(stream)
        return stream

    Path.open = open_file


_install()
