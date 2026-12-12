"""Owned spawned server barriers shared by pytest and installed qualification."""

import json
import sqlite3
from pathlib import Path
from threading import Event

from dsnnml.inference import InferenceEngine
from dsnnml.inference.grpc_server import create_server
from dsnnml.inference.transition_store import TransitionCheckpointStore


def _serve_before_commit(models, transitions, signal):
    engine = InferenceEngine(registry_dir=models)
    original_connect = sqlite3.connect
    database = str(Path(transitions) / "transitions.sqlite3")

    class PausedConnection(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            cursor = super().execute(sql, parameters)
            # Only the external SQLite adapter is instrumented. The INSERT has
            # really executed in the production store's still-open transaction.
            if sql.startswith("INSERT OR REPLACE INTO transitions "):
                payload = json.loads(parameters[4])
                if payload.get("next_step") == 2:
                    signal.send(("write_uncommitted", parameters[0], self.in_transaction))
                    if not Event().wait(30):
                        raise RuntimeError("test parent did not stop the uncommitted child")
            return cursor

    def connect(path, *args, **kwargs):
        if str(path) == database:
            kwargs["factory"] = PausedConnection
        return original_connect(path, *args, **kwargs)

    sqlite3.connect = connect
    server = create_server(engine, host="127.0.0.1", port=0, transition_dir=transitions)
    server.start()
    try:
        signal.send(("ready", server._port))
        signal.recv()
    finally:
        server.stop(0).wait(5)
        sqlite3.connect = original_connect
        signal.close()


def _serve_at_commit(models, transitions, signal):
    engine = InferenceEngine(registry_dir=models)
    original = TransitionCheckpointStore.save

    def save(self, identity, payload, **kwargs):
        revision = original(self, identity, payload, **kwargs)
        if payload.get("next_step") == 1:
            signal.send(("committed", identity))
            # The parent terminates this test child while both in-memory tracks
            # are still at step zero and no response has been constructed.
            assert Event().wait(30), "test parent did not terminate committed child"
        return revision

    TransitionCheckpointStore.save = save
    server = create_server(engine, host="127.0.0.1", port=0, transition_dir=transitions)
    server.start()
    try:
        signal.send(("ready", server._port))
        signal.recv()
    finally:
        server.stop(0).wait(5)
        signal.close()
