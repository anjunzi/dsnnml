"""Atomic search progress evidence; not yet an authorization to resume training."""

import hashlib
import json
import os
import time
import uuid
from pathlib import Path


class SearchJournal:
    def __init__(self, attempt, context):
        self.attempt = Path(attempt)
        self.attempt.mkdir(parents=True, exist_ok=False)
        self.path = self.attempt / "search-state.json"
        self.started = time.perf_counter()
        self.state = {"schema_version": "1.0", "kind": "cnn_search_progress",
                      "run_id": context.runtime.run_id, "node_id": context.node_id,
                      "execution_fingerprint": context.execution_fingerprint,
                      "device": context.runtime.device, "parameters": context.parameters,
                      "inputs": {name: ref.to_dict() for name, ref in context.inputs.items()},
                      "search_resume_supported": False, "trials": [], "phase": "initialized",
                      "elapsed_seconds_observed": 0., "budget_scope": "current_attempt_only"}
        self.transition("initialized")

    def transition(self, phase, **updates):
        state = {**self.state, **updates, "phase": phase,
                 "elapsed_seconds_observed": max(0., time.perf_counter() - self.started)}
        encoded = json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False)
        temporary = self.path.with_name("." + self.path.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary.exists():
                temporary.unlink()
        self.state = state

    def record_trial(self, record, trial_root):
        # Record the bounded JSON pointer, never deserialize a model here.
        pointers = list(trial_root.glob("checkpoints/in_progress/*-resume.json"))
        if len(pointers) != 1:
            raise ValueError("completed HPO trial requires one checkpoint manifest")
        pointer = pointers[0]
        if pointer.resolve() != pointer.absolute() or pointer.stat().st_size > 65536:
            raise ValueError("HPO checkpoint manifest is outside supported bounds")
        raw = pointer.read_bytes()
        manifest = json.loads(raw)
        snapshot = {"path": pointer.relative_to(self.attempt).as_posix(),
                    "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw),
                    "manifest": manifest, "checkpoint_bytes_revalidated": False}
        self.transition("trial_completed", active_trial=record["trial"],
                        trials=[*self.state["trials"], {**record, "checkpoint_pointer": snapshot}])
