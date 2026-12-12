"""Opt-in filesystem fault in real test-owned spawned workers; no app imports."""
import json
import os
from contextlib import contextmanager
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_CANDIDATE_READ_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "candidate-read-fault.json").read_text("utf-8"))
    jobs, target = (Path(settings[key]).resolve() for key in ("jobs", "target"))
    jobs.relative_to(root)
    target.relative_to(root)
    original = os.replace
    fired = []

    if settings.get("mode") == "audit_read":
        trigger = Path(settings["trigger"]).resolve()
        trigger.relative_to(root)
        original_open = Path.open

        def audited_open(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if path.resolve() == trigger and "r" in mode:
                with original_open(root / "protected-file-opens.jsonl", "a") as stream:
                    stream.write(json.dumps(dict(file=str(trigger))) + "\n")
            return original_open(path, *args, **kwargs)

        Path.open = audited_open
        return

    def mark(observation, protected=None):
        with ((target if protected is None else protected) / ".maintainer-store.json").open("x") as stream:
            stream.write('{"contract":"unverifiable-synthetic-storage"}')
        fired.append(1)
        with (root / "candidate-read-fault-observed.json").open("x") as stream:
            json.dump(observation, stream)

    if settings.get("mode") == "cross_role":
        triggers = {Path(path).resolve() for path in settings["triggers"]}
        assert len(triggers) == 2
        for path in triggers:
            path.relative_to(root)
        original_open = Path.open
        first = []

        @contextmanager
        def cross_stream(stream, path):
            with stream:
                yield stream
            if not first:
                first.append(path)
            elif path != first[0] and not fired:
                mark(dict(event="cross_role", file=str(path), protected=str(first[0])), first[0].parent)

        def open_cross(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            mode = args[0] if args else kwargs.get("mode", "r")
            resolved = path.resolve()
            if not fired and resolved in triggers and "r" in mode:
                return cross_stream(stream, resolved)
            return stream

        Path.open = open_cross
        return

    if settings.get("mode") == "read_close":
        trigger = Path(settings["trigger"]).resolve()
        trigger.relative_to(root)
        original_open = Path.open

        @contextmanager
        def observed_stream(stream):
            with stream:
                yield stream
            mark(dict(event="read_close", file=str(trigger)))

        def open_file(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            mode = args[0] if args else kwargs.get("mode", "r")
            if not fired and path.resolve() == trigger and "r" in mode:
                return observed_stream(stream)
            return stream

        Path.open = open_file
        return

    def replace(source, destination, *args, **kwargs):
        result = original(source, destination, *args, **kwargs)
        path = Path(destination).resolve()
        if (not fired and path.parent.name == "in_progress" and path.parent.parent.name == "checkpoints"
                and path.parent.parent.parent.parent == jobs
                and path.parent.parent.parent.name != settings["parent"] and path.name.endswith("-resume.json")):
            state = json.loads(path.read_text("utf-8"))
            if state["completed_epoch"] == 1 and state.get("completed_batches", 0) == 0:
                mark(dict(run_id=path.parent.parent.parent.name, completed_epoch=1))
        return result

    os.replace = replace


_install()
