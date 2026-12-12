"""Protect source after the retry worker observes its absent local manifest."""
import json
import os
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_SOURCE_READ_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "source-read-fault.json").read_text())
    source = Path(settings["target"]).resolve().parent
    workspace = Path(settings["workspace"]).resolve()
    source.relative_to(root)
    workspace.relative_to(root)
    assert type(settings["protect"]) is bool
    local = workspace / "checkpoints/in_progress"
    resolve, opener, fired = Path.resolve, Path.open, []

    def resolve_path(path, *args, **kwargs):
        try:
            return resolve(path, *args, **kwargs)
        except FileNotFoundError:
            if not fired and path.parent == local and path.name.endswith("-resume.json"):
                fired.append(1)
                if settings["protect"]:
                    with opener(source / ".maintainer-store.json", "x") as stream:
                        stream.write('{"contract":"unverifiable-synthetic-storage"}')
                with opener(root / "source-read-observed.json", "x") as stream:
                    json.dump(dict(source=str(source), protected=settings["protect"]), stream)
            raise

    def open_file(path, *args, **kwargs):
        if fired and settings["protect"] and path.parent == source and path.name != ".maintainer-store.json":
            with opener(root / "protected-source-opens.jsonl", "a") as stream:
                stream.write(json.dumps(dict(path=str(path))) + "\n")
            raise OSError("synthetic protected source read blocked")
        return opener(path, *args, **kwargs)

    Path.resolve, Path.open = resolve_path, open_file


_install()
