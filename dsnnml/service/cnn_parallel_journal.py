"""Single-parent parallel candidate evidence; never recovery authorization."""

import copy
import hashlib
import json
import math
import os
import re
import time
import uuid
from pathlib import Path

from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot, validate_trial_record


def validate_worker_exits(receipts, candidate_count):
    if not isinstance(receipts, list) or len(receipts) > candidate_count:
        raise ValueError("invalid parallel worker exit receipts")
    seen = set()
    for record in receipts:
        if (not isinstance(record, dict) or set(record) != {"candidate", "pid", "exitcode"}
                or type(record["candidate"]) is not int or not 0 <= record["candidate"] < candidate_count
                or record["candidate"] in seen or type(record["pid"]) is not int or record["pid"] <= 0
                or type(record["exitcode"]) is not int):
            raise ValueError("invalid parallel worker exit receipt")
        seen.add(record["candidate"])


def recovery_charges(budget, candidates):
    """Validate internal inherited ledger structure; not source authorization."""
    if budget is None:
        return [item.get("epochs", 20) for item in candidates]
    required = {"source_run_id", "source_journal_sha256", "prior_reserved_epochs", "prior_elapsed_seconds", "actions"}
    if (not isinstance(budget, dict) or set(budget) != required
            or not isinstance(budget["source_run_id"], str) or not budget["source_run_id"]
            or not isinstance(budget["source_journal_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", budget["source_journal_sha256"])
            or type(budget["prior_reserved_epochs"]) is not int or not 0 <= budget["prior_reserved_epochs"] <= 256
            or type(budget["prior_elapsed_seconds"]) not in (int, float)
            or not math.isfinite(budget["prior_elapsed_seconds"]) or budget["prior_elapsed_seconds"] < 0
            or not isinstance(budget["actions"], list) or len(budget["actions"]) != len(candidates)):
        raise ValueError("invalid parallel inherited budget")
    charges = []
    for index, (action, parameters) in enumerate(zip(budget["actions"], candidates)):
        if (not isinstance(action, dict) or set(action) != {"trial", "action", "additional_reserved_epochs", "required_progress"}
                or type(action["trial"]) is not int or action["trial"] != index + 1):
            raise ValueError("invalid parallel recovery action")
        mode, progress = action["action"], action["required_progress"]
        epochs = parameters.get("epochs", 20)
        if mode == "resume":
            if (not isinstance(progress, list) or len(progress) != 2
                    or any(type(v) is not int for v in progress) or not 0 <= progress[0] <= epochs
                    or progress[1] < 0 or progress == [0, 0] or (progress[0] == epochs and progress[1] != 0)):
                raise ValueError("invalid parallel required progress")
            charge = int(progress[0] < epochs)
        elif mode in ("start", "reuse") and progress is None:
            charge = epochs if mode == "start" else 0
        else:
            raise ValueError("invalid parallel recovery action")
        if type(action["additional_reserved_epochs"]) is not int or action["additional_reserved_epochs"] != charge:
            raise ValueError("parallel recovery charge mismatch")
        charges.append(charge)
    if budget["prior_reserved_epochs"] + sum(charges) > 256:
        raise ValueError("parallel inherited budget exhausted")
    minimum_prior = sum(parameters.get("epochs", 20)
        for action, parameters in zip(budget["actions"], candidates) if action["action"] != "start")
    if budget["prior_reserved_epochs"] < minimum_prior:
        raise ValueError("parallel inherited budget undercounts prior training")
    return charges


class ParallelSearchJournal:
    """Owned fresh attempt, one parent writer, one-based candidate numbers.

    Reserve before spawn, complete only after the worker has stopped writing.
    No reopen, replay, cross-process writers or training resume is provided yet.
    Failed persistence fences this instance, including ambiguous replace errors.
    """

    def __init__(self, attempt, context, *, max_workers=2, started_at=None):
        now = time.monotonic()
        if started_at is not None and (type(started_at) not in (int, float)
                or not math.isfinite(started_at) or not 0 <= started_at <= now):
            raise ValueError("invalid parallel attempt start time")
        if type(max_workers) is not int or not 1 <= max_workers <= 2:
            raise ValueError("parallel max_workers must be 1 or 2")
        self._candidates = plan_cnn_search(context.parameters)
        self._component, self._node = context.component, context.node_id
        self._multi = "multi_objective" in context.parameters["hpo"]
        self._workers = max_workers
        self.attempt = Path(attempt).absolute()
        if self.attempt.resolve() != self.attempt:
            raise ValueError("parallel attempt must not be redirected")
        self.attempt.mkdir(parents=True, exist_ok=False)
        self.path = self.attempt / "parallel-search-state.json"
        self._fenced = False
        self._started = now if started_at is None else started_at
        self._state = {}
        self._write({"schema_version": "1.3", "kind": "cnn_parallel_search_progress",
            "worker_exits": None,
            "inherited_budget": None, "attempt_elapsed_seconds": 0.,
            "search_identity": None,
            "run_id": context.runtime.run_id, "node_id": context.node_id,
            "execution_fingerprint": context.execution_fingerprint,
            "parameters": copy.deepcopy(context.parameters),
            "inputs": {name: ref.to_dict() for name, ref in context.inputs.items()},
            "device": context.runtime.device, "max_workers": max_workers,
            "reserved_epochs": 0, "recovery_ready": False, "search_resume_supported": False,
            "phase": "running", "elapsed_seconds": 0.,
            "candidates": [{"trial": i + 1, "parameters": parameters, "status": "pending",
                            "execution_fingerprint": hashlib.sha256(json.dumps({
                                "contract": "cnn-search-v1", "parent": context.execution_fingerprint,
                                "parameters": parameters, "trial": i}, sort_keys=True).encode()).hexdigest(),
                            "checkpoint_pointer": None, "record": None}
                           for i, parameters in enumerate(self._candidates)]})

    @property
    def state(self):
        return copy.deepcopy(self._state)

    def _write(self, state):
        if self._fenced:
            raise RuntimeError("parallel journal unavailable after persistence failure")
        observed = max(0., time.monotonic() - self._started)
        prior = (state["inherited_budget"] or {}).get("prior_elapsed_seconds", 0.)
        state = {**state, "elapsed_seconds": prior + observed, "attempt_elapsed_seconds": observed}
        raw = json.dumps(state, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("parallel journal exceeds 2MiB")
        temporary = self.path.with_name("." + uuid.uuid4().hex + ".tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        except Exception:
            self._fenced = True
            raise
        finally:
            if temporary.exists():
                temporary.unlink()
        self._state = copy.deepcopy(state)

    def _candidate(self, number):
        if self._fenced:
            raise RuntimeError("parallel journal unavailable after persistence failure")
        if type(number) is not int or not 1 <= number <= len(self._candidates):
            raise ValueError("invalid parallel candidate number")
        state = self.state
        if state["phase"] != "running":
            raise ValueError("parallel journal is terminal")
        return state, state["candidates"][number - 1]

    def reserve(self, number):
        state, candidate = self._candidate(number)
        if state["worker_exits"] is not None:
            raise ValueError("parallel worker session already closed")
        if state["search_identity"] is None:
            raise ValueError("parallel search identity must be bound before reservation")
        if candidate["status"] != "pending":
            raise ValueError("parallel candidate already reserved")
        if sum(item["status"] == "reserved" for item in state["candidates"]) >= self._workers:
            raise ValueError("parallel active candidate limit exceeded")
        epochs = recovery_charges(state["inherited_budget"], self._candidates)[number - 1]
        if state["reserved_epochs"] + epochs > 256:
            raise ValueError("parallel reserved epoch budget exceeded")
        state["reserved_epochs"] += epochs
        candidate["status"] = "reserved"
        self._write(state)

    def record_worker_exits(self, receipts):
        if self._state["phase"] != "running" or self._state["worker_exits"] is not None:
            raise ValueError("parallel worker exits already sealed")
        validate_worker_exits(receipts, len(self._candidates))
        self._write({**self.state, "worker_exits": copy.deepcopy(receipts)})

    def inherit_budget(self, plan):
        """Install an audited plan once, before any reservation or import."""
        state = self.state
        if (state["phase"] != "running" or state["inherited_budget"] is not None
                or state["reserved_epochs"] or any(item["status"] != "pending" for item in state["candidates"])):
            raise ValueError("parallel budget inheritance must precede reservations")
        if not isinstance(plan, dict) or not state["search_identity"] or plan.get("search_identity") != state["search_identity"]:
            raise ValueError("parallel inherited search identity mismatch")
        keys = ("source_run_id", "source_journal_sha256", "prior_reserved_epochs", "prior_elapsed_seconds", "actions")
        budget = {key: copy.deepcopy(plan.get(key)) for key in keys}
        recovery_charges(budget, self._candidates)
        if budget["source_run_id"] == state["run_id"]:
            raise ValueError("parallel cannot inherit its own budget")
        self._write({**state, "inherited_budget": budget, "reserved_epochs": budget["prior_reserved_epochs"]})

    def bind_identity(self, identity):
        if self._state["phase"] != "running" or self._state["search_identity"] is not None:
            raise ValueError("parallel search identity is already bound or terminal")
        if not isinstance(identity, dict) or not identity:
            raise ValueError("parallel search identity must be a nonempty object")
        self._write({**self.state, "search_identity": copy.deepcopy(identity)})

    def record_progress(self, number):
        """Observe a quiescent saved generation; caller coordinates worker pause.

        Snapshot bytes must stay fixed while read. This is not a polling reader
        of a concurrently replaced checkpoint, nor permission to load its state.
        """
        state, candidate = self._candidate(number)
        if candidate["status"] != "reserved":
            raise ValueError("parallel progress requires reserved candidate")
        snapshot = checkpoint_snapshot(self.attempt, number, self._component, self._node,
            candidate["parameters"].get("epochs", 20), require_completed=False)
        self._check_identity(candidate, snapshot)
        previous = candidate["checkpoint_pointer"]
        if previous is not None:
            def position(item):
                manifest = item["manifest"]
                return manifest["completed_epoch"], manifest.get("completed_batches", 0)
            if position(snapshot) < position(previous):
                raise ValueError("parallel checkpoint progress regressed")
            if position(snapshot) == position(previous) and snapshot != previous:
                raise ValueError("parallel checkpoint changed without progress")
        candidate["checkpoint_pointer"] = snapshot
        self._write(state)

    def finish(self, phase, *, check_before_seal=None):
        """Seal only after all owned workers have stopped; never refund epochs.

        evaluated means candidates verified, NOT selected artifact publication.
        Failure/cancellation keeps every reserved candidate's last observation.
        """
        if self._fenced:
            raise RuntimeError("parallel journal unavailable after persistence failure")
        if self._state["phase"] != "running":
            raise ValueError("parallel journal is terminal")
        if phase not in ("failed", "canceled", "evaluated"):
            raise ValueError("invalid parallel terminal phase")
        records = self.verified_records() if phase == "evaluated" else None
        if check_before_seal is not None:
            check_before_seal()
        self._write({**self.state, "phase": phase})
        return records

    def delivery_transition(self, phase):
        allowed = {"evaluated": {"delivering"}, "delivering": {"delivered", "failed", "canceled"}}
        if phase not in allowed.get(self._state["phase"], set()):
            raise ValueError("invalid parallel delivery transition")
        if any(item["status"] != "completed" for item in self._state["candidates"]):
            raise ValueError("parallel delivery requires all candidates completed")
        self._write({**self.state, "phase": phase})

    def complete(self, number, record, cancellation_token=None):
        state, candidate = self._candidate(number)
        if candidate["status"] != "reserved":
            raise ValueError("parallel completion requires reserved candidate")
        record = copy.deepcopy(record)
        validate_trial_record(record, number, candidate["parameters"], require_parameter_count=self._multi)
        snapshot = checkpoint_snapshot(self.attempt, number, self._component, self._node,
            candidate["parameters"].get("epochs", 20), cancellation_token=cancellation_token)
        self._check_identity(candidate, snapshot)
        candidate.update(status="completed", record=record, checkpoint_pointer=snapshot)
        self._write(state)

    @staticmethod
    def _check_identity(candidate, snapshot):
        if snapshot["manifest"]["execution_fingerprint"] != candidate["execution_fingerprint"]:
            raise ValueError("parallel checkpoint candidate identity mismatch")

    def verified_records(self, cancellation_token=None):
        if self._fenced:
            raise RuntimeError("parallel journal unavailable after persistence failure")
        if any(item["status"] != "completed" for item in self._state["candidates"]):
            raise ValueError("parallel search has incomplete candidates")
        for item in self._state["candidates"]:
            validate_trial_record(item["record"], item["trial"], item["parameters"],
                                  require_parameter_count=self._multi)
            checkpoint_snapshot(self.attempt, item["trial"], self._component, self._node,
                item["parameters"].get("epochs", 20), expected=item["checkpoint_pointer"],
                cancellation_token=cancellation_token)
        return [copy.deepcopy(item["record"]) for item in self._state["candidates"]]
