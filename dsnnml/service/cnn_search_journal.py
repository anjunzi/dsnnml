"""Atomic search progress evidence; not yet an authorization to resume training."""

import json
import os
import time
import uuid
from pathlib import Path

from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot, validate_trial_record


class SearchJournal:
    def __init__(self, attempt, context):
        self.attempt = Path(attempt)
        self.attempt.mkdir(parents=True, exist_ok=False)
        self.path = self.attempt / "search-state.json"
        self.started = time.perf_counter()
        self.component = context.component
        self.node_id = context.node_id
        self.candidates = plan_cnn_search(context.parameters)
        self.require_parameter_count = "multi_objective" in context.parameters["hpo"]
        self.state = {"schema_version": "1.2", "kind": "cnn_search_progress",
                      "run_id": context.runtime.run_id, "node_id": context.node_id,
                      "execution_fingerprint": context.execution_fingerprint,
                      "device": context.runtime.device, "parameters": context.parameters,
                      "inputs": {name: ref.to_dict() for name, ref in context.inputs.items()},
                      "search_resume_supported": True, "trials": [], "phase": "initialized",
                      "recovery_ready": False, "prior_elapsed_seconds": 0., "reserved_epochs": 0,
                      "active_checkpoint": None,
                      "elapsed_seconds_observed": 0., "budget_scope": "direct_retry_lineage"}
        self.transition("initialized")

    def transition(self, phase, **updates):
        state = {**self.state, **updates, "phase": phase,
                 "elapsed_seconds_observed": max(0., time.perf_counter() - self.started)}
        state["elapsed_seconds_total"] = state["prior_elapsed_seconds"] + state["elapsed_seconds_observed"]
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

    def record_trial(self, record, trial_root, cancellation_token=None):
        number = len(self.state["trials"]) + 1
        if number > len(self.candidates):
            raise ValueError("HPO completed candidate count exceeds plan")
        if Path(trial_root).absolute() != (self.attempt / f"trial-{number:03d}").absolute():
            raise ValueError("HPO candidate directory does not match plan")
        validate_trial_record(record, number, self.candidates[number - 1],
                              require_parameter_count=self.require_parameter_count)
        snapshot = checkpoint_snapshot(self.attempt, number, self.component, self.node_id,
                                       self.candidates[number - 1].get("epochs", 20),
                                       cancellation_token=cancellation_token)
        self.transition("trial_completed", active_trial=record["trial"], active_checkpoint=None,
                        trials=[*self.state["trials"], {**record, "checkpoint_pointer": snapshot}])

    def record_progress(self, number):
        """Finish recording a saved generation before honoring pending cancellation."""
        if number != len(self.state["trials"]) + 1 or self.state.get("active_trial") != number:
            raise ValueError("HPO active candidate does not match the search plan")
        parameters = self.candidates[number - 1]
        try:
            snapshot = checkpoint_snapshot(self.attempt, number, self.component, self.node_id,
                                           parameters.get("epochs", 20), require_completed=False)
            self.transition(self.state["phase"], active_checkpoint={
                "trial": number, "parameters": parameters, "checkpoint_pointer": snapshot})
        except Exception:
            # The terminal writer must not authorize an unrecorded generation.
            self.state = {**self.state, "recovery_ready": False}
            raise

    def verify_completed_trials(self, cancellation_token=None):
        if len(self.state["trials"]) != len(self.candidates):
            raise ValueError("HPO search has incomplete candidates")
        for number, (record, parameters) in enumerate(zip(self.state["trials"], self.candidates), 1):
            validate_trial_record(record, number, parameters,
                                  require_parameter_count=self.require_parameter_count)
            checkpoint_snapshot(self.attempt, number, self.component, self.node_id,
                                parameters.get("epochs", 20), expected=record["checkpoint_pointer"],
                                cancellation_token=cancellation_token)
