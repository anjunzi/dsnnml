"""Protect a synthetic selected source after SQLite returns advisory index rows."""
import json
import os
import sqlite3
from pathlib import Path


def _install():
    value = os.environ.get("DSNNML_TEST_INDEX_READ_ROOT")
    if not value:
        return
    root = Path(value).resolve()
    settings = json.loads((root / "index-read-fault.json").read_text())
    target = Path(settings["target"]).resolve()
    index = Path(settings["index"]).resolve()
    target.relative_to(root)
    index.relative_to(root)
    progress = target.parent
    source = progress.parent.parent.name
    manifest, = progress.glob("*-resume.json")
    phase = settings.get("phase", "index_rows")
    assert phase in {"index_rows", "index_identity"}
    connect, resolve, fired, selected = sqlite3.connect, Path.resolve, [], []

    def observe():
        if not fired:
            fired.append(1)
            if settings["protect"]:
                with (progress / ".maintainer-store.json").open("x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            with (root / "index-read-observed.json").open("x") as stream:
                json.dump(dict(source=source, protected=settings["protect"]), stream)

    class Cursor:
        def __init__(self, cursor):
            self.cursor = cursor

        def fetchall(self):
            rows = self.cursor.fetchall()
            assert any(row["source_job_id"] == source for row in rows)
            selected.append(1)
            if phase == "index_rows":
                observe()
            return rows

    class Connection(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            normalized = " ".join(sql.upper().split())
            if fired and settings["protect"] and normalized.startswith("DELETE FROM EPOCH_CHECKPOINTS"):
                with (root / "protected-index-writes.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(sql=normalized, parameters=parameters)) + "\n")
                raise sqlite3.OperationalError("synthetic protected index deletion blocked")
            cursor = super().execute(sql, parameters)
            if normalized.startswith("SELECT SOURCE_JOB_ID, MANIFEST_NAME, COMPLETED_EPOCH FROM EPOCH_CHECKPOINTS"):
                return Cursor(cursor)
            return cursor

    def connect_index(database, *args, **kwargs):
        if isinstance(database, (str, os.PathLike)) and Path(database).resolve() == index:
            kwargs["factory"] = Connection
        return connect(database, *args, **kwargs)

    def resolve_path(path, *args, **kwargs):
        if selected and path == manifest and kwargs.get("strict") is True:
            observe()
            raise FileNotFoundError("synthetic selected manifest became inaccessible")
        return resolve(path, *args, **kwargs)

    sqlite3.connect, Path.resolve = connect_index, resolve_path


_install()
