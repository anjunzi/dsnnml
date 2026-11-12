"""Internal, owned-directory TPE proposal journal; not training authorization.

Immutable numbered snapshots use no-overwrite hard-link publication. The caller
owns the directory and its parents; hostile concurrent filesystem mutation and
host power loss are not covered. CNN observations require completed-only restore.
"""

import hashlib
import json
import os
import re
import uuid
from pathlib import Path

from dsnnml._paths import io_path
from dsnnml.training.tpe_replay import next_tpe_event

MAX_BYTES = 2 * 1024 * 1024
MAX_REVISIONS = 513
MAX_RESERVED_EPOCHS = 256


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate journal JSON key")
        value[key] = item
    return value


class TPEProposalJournal:
    def __init__(self, directory, identity):
        if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
            raise ValueError("trusted search identity SHA-256 required")
        self.directory = Path(directory).absolute()
        self.identity = identity

    def _owned_path(self):
        if (self.directory.resolve() != self.directory
                or any(p.is_symlink() for p in (self.directory, *self.directory.parents))):
            raise ValueError("journal requires owned non-linked path")

    def initialize(self, spec, *, max_reserved_epochs=MAX_RESERVED_EPOCHS, cancellation_token=None):
        # Validate and replay before reserving a directory. No candidate is
        # returned to a worker until a subsequent proposal commit succeeds.
        if type(max_reserved_epochs) is not int or not 1 <= max_reserved_epochs <= MAX_RESERVED_EPOCHS:
            raise ValueError("invalid TPE epoch budget")
        next_tpe_event(spec, [], cancellation_token=cancellation_token)
        self._owned_path()
        io_path(self.directory).mkdir(exist_ok=False)
        state = {"version": "tpe-proposal-journal-v3", "identity": self.identity,
                 "revision": 0, "previous_sha256": None, "spec": spec, "history": [], "receipts": [],
                 "epoch_budget": {"limit": max_reserved_epochs, "reserved": 0, "reservations": []}}
        self._publish(state)
        return self.read()

    def _publish(self, state):
        encoded = _bytes(state)
        if len(encoded) > MAX_BYTES or state["revision"] >= MAX_REVISIONS:
            raise ValueError("TPE journal budget exceeded")
        self._owned_path()
        target = io_path(self.directory / f"{state['revision']:04d}.json")
        temporary = io_path(self.directory / (".pending-" + uuid.uuid4().hex))
        try:
            with temporary.open("xb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, target)  # Atomic no-replace; conflict propagates.
        finally:
            if temporary.exists():
                temporary.unlink()

    def read(self):
        self._owned_path()
        entries = []
        for path in io_path(self.directory).iterdir():
            entries.append(path)
            if len(entries) > MAX_REVISIONS * 2:
                raise ValueError("TPE journal directory budget exceeded")
        files = []
        for path in entries:
            if path.is_symlink() or not path.is_file():
                raise ValueError("journal entries must be regular files")
            if re.fullmatch(r"[0-9]{4}\.json", path.name):
                files.append(path)
            elif not re.fullmatch(r"\.pending-[0-9a-f]{32}", path.name):
                raise ValueError("unexpected TPE journal entry")
        files.sort()
        if not files or len(files) > MAX_REVISIONS:
            raise ValueError("missing or excessive TPE journal revisions")
        previous, latest = None, None
        for index, path in enumerate(files):
            if path.name != f"{index:04d}.json":
                raise ValueError("noncontiguous TPE journal revisions")
            with path.open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("oversized TPE journal revision")
            state = json.loads(raw, object_pairs_hook=_object)
            if (not isinstance(state, dict) or set(state) != {
                    "version", "identity", "revision", "previous_sha256", "spec", "history", "receipts", "epoch_budget"}
                    or state["version"] != "tpe-proposal-journal-v3"
                    or state["identity"] != self.identity or type(state["revision"]) is not int
                    or state["revision"] != index or state["previous_sha256"] != previous):
                raise ValueError("TPE journal identity or revision chain mismatch")
            self._validate_epoch_budget(state)
            if index == 0:
                if state["history"] != [] or state["receipts"] != [] or state["epoch_budget"]["reserved"] != 0:
                    raise ValueError("initial TPE history must be empty")
            else:
                self._validate_transition(latest, state)
            previous = hashlib.sha256(raw).hexdigest()
            latest = state
        return {"state": latest, "sha256": previous}

    def _validate_transition(self, before, after):
        from dsnnml.service.tpe_cnn_evidence import validate_receipt

        old, new = before["history"], after["history"]
        if (after["spec"] != before["spec"] or not isinstance(new, list)
                or not isinstance(after["receipts"], list)):
            raise ValueError("invalid TPE journal transition")
        if after["epoch_budget"] != before["epoch_budget"]:
            a, b = before["epoch_budget"], after["epoch_budget"]
            if (new != old or after["receipts"] != before["receipts"] or b["limit"] != a["limit"]
                    or len(b["reservations"]) != len(a["reservations"]) + 1
                    or b["reservations"][:-1] != a["reservations"] or not old
                    or old[-1].get("kind") != "pending"
                    or b["reservations"][-1]["number"] != old[-1]["number"]):
                raise ValueError("TPE epoch reservation must append for the pending candidate")
            return
        if len(new) == len(old) + 1 and new[:-1] == old and after["receipts"] == before["receipts"]:
            if not isinstance(new[-1], dict) or new[-1].get("kind") not in {"pending", "duplicate"}:
                raise ValueError("TPE proposals cannot append observations")
            return
        if (not old or len(new) != len(old) or new[:-1] != old[:-1]
                or old[-1].get("kind") != "pending" or not isinstance(new[-1], dict)
                or new[-1].get("kind") != "completed"
                or {**new[-1], "kind": "pending", "value": None} != old[-1]
                or len(after["receipts"]) != len(before["receipts"]) + 1
                or after["receipts"][:-1] != before["receipts"]):
            raise ValueError("TPE completion must replace exactly the pending event")
        validate_receipt(self.identity, new[-1], after["receipts"][-1], spec=after["spec"])
        reservation = self._reservation(after, new[-1]["number"])
        receipt = after["receipts"][-1]
        if (reservation is None or reservation["parameters"] != receipt["record"]["parameters"]
                or reservation["fingerprint"] != receipt["fingerprint"]):
            raise ValueError("TPE completion differs from its epoch reservation")

    @staticmethod
    def _reservation(state, number):
        return next((item for item in state["epoch_budget"]["reservations"] if item["number"] == number), None)

    def _validate_epoch_budget(self, state):
        from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint

        if state["spec"].get("version") == "finite-tpe-multi-objective-replay-v1":
            from dsnnml.training.tpe_replay import _validate

            _validate(state["spec"], state["history"])
        budget = state["epoch_budget"]
        if (not isinstance(budget, dict) or set(budget) != {"limit", "reserved", "reservations"}
                or type(budget["limit"]) is not int or not 1 <= budget["limit"] <= MAX_RESERVED_EPOCHS
                or type(budget["reserved"]) is not int or not 0 <= budget["reserved"] <= budget["limit"]
                or not isinstance(budget["reservations"], list) or len(budget["reservations"]) > 16
                or not isinstance(state["history"], list)):
            raise ValueError("invalid TPE epoch budget")
        total, previous = 0, -1
        for item in budget["reservations"]:
            if (not isinstance(item, dict) or set(item) != {"number", "parameters", "fingerprint"}
                    or type(item["number"]) is not int or not previous < item["number"] < len(state["history"])
                    or not isinstance(item["parameters"], dict)):
                raise ValueError("invalid TPE epoch reservation")
            event = state["history"][item["number"]]
            parameters = item["parameters"]
            epochs = parameters.get("epochs")
            if (not isinstance(event, dict) or event.get("kind") not in {"pending", "completed"}
                    or not isinstance(event.get("params"), dict)
                    or type(epochs) is not int or not 1 <= epochs <= MAX_RESERVED_EPOCHS
                    or any(key not in parameters or type(parameters[key]) is not type(value)
                           or parameters[key] != value for key, value in event["params"].items())
                    or item["fingerprint"] != candidate_fingerprint(self.identity, event, parameters)):
                raise ValueError("TPE epoch reservation candidate mismatch")
            total += epochs
            previous = item["number"]
        if total != budget["reserved"]:
            raise ValueError("TPE epoch reservation total mismatch")

    def reserve_cnn(self, expected_revision, context):
        """Persist the entire candidate epoch cost before a trusted caller trains.

        Reservations never refund and a reopened reservation is not a new permit
        to train. Resuming an interrupted candidate requires a future, separate
        verified progress/replay-budget path; this method rejects double use.
        """
        from dsnnml.service.tpe_cnn_evidence import cnn_candidate

        snapshot = self.read()
        state = snapshot["state"]
        if type(expected_revision) is not int or state["revision"] != expected_revision:
            raise ValueError("stale TPE journal revision")
        result = next_tpe_event(state["spec"], state["history"], cancellation_token=context.cancellation_token)
        if result["status"] != "resume_pending":
            raise ValueError("TPE reservation requires a pending suggestion")
        candidate = cnn_candidate(self.identity, result["event"], context, self.directory.parent)
        if self._reservation(state, candidate["number"]) is not None:
            raise ValueError("TPE candidate already reserved; verified recovery is required")
        if any(context.runtime.local_workspace().iterdir()):
            raise ValueError("TPE initial reservation requires an empty candidate directory")
        budget = state["epoch_budget"]
        reserved = budget["reserved"] + candidate["parameters"]["epochs"]
        if reserved > budget["limit"]:
            raise TimeoutError("TPE cumulative epoch budget exhausted")
        updated = {**state, "revision": expected_revision + 1, "previous_sha256": snapshot["sha256"],
                   "epoch_budget": {**budget, "reserved": reserved,
                                    "reservations": [*budget["reservations"], candidate]}}
        self._validate_epoch_budget(updated)
        self._validate_transition(state, updated)
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested("tpe_before_reservation_commit")
        self._publish(updated)
        return {"revision": updated["revision"], "reservation": candidate}

    def complete_cnn(self, expected_revision, context):
        """Commit a score extracted by the real completed-checkpoint validator.

        No score argument is accepted. A competing/stale commit is never replaced;
        after an ambiguous failure callers must reread before deciding to retry.
        """
        from dsnnml.service.tpe_cnn_evidence import (
            cnn_candidate,
            cnn_completion,
            completion_observation,
        )

        snapshot = self.read()
        state = snapshot["state"]
        if type(expected_revision) is not int or state["revision"] != expected_revision:
            raise ValueError("stale TPE journal revision")
        result = next_tpe_event(state["spec"], state["history"],
                                cancellation_token=context.cancellation_token)
        if result["status"] != "resume_pending":
            raise ValueError("TPE completion requires a pending suggestion")
        candidate = cnn_candidate(self.identity, result["event"], context, self.directory.parent)
        if self._reservation(state, result["event"]["number"]) != candidate:
            raise ValueError("TPE completion requires its unchanged epoch reservation")
        receipt = cnn_completion(self.identity, result["event"], context, self.directory.parent)
        event = {**result["event"], "kind": "completed",
                 "value": completion_observation(state["spec"], receipt["record"])}
        updated = {**state, "revision": expected_revision + 1, "previous_sha256": snapshot["sha256"],
                   "history": [*state["history"][:-1], event], "receipts": [*state["receipts"], receipt]}
        self._validate_transition(state, updated)
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested("tpe_before_completion_commit")
        self._publish(updated)
        return {"revision": updated["revision"], "event": event}

    def propose(self, expected_revision, *, cancellation_token=None):
        snapshot = self.read()
        state = snapshot["state"]
        if type(expected_revision) is not int or state["revision"] != expected_revision:
            raise ValueError("stale TPE journal revision")
        result = next_tpe_event(state["spec"], state["history"], cancellation_token=cancellation_token)
        if result["status"] == "append_event":
            updated = {**state, "revision": expected_revision + 1,
                       "previous_sha256": snapshot["sha256"],
                       "history": [*state["history"], result["event"]]}
            self._publish(updated)
            return {"revision": updated["revision"], **result}
        return {"revision": expected_revision, **result}

    def inherit_to(self, directory, *, expected_sha256, cancellation_token=None):
        """Copy a pinned committed chain once; never initialize a fresh search.

        The caller must have stopped-source authority and a separately reserved
        replay budget. The copied epoch ledger is historical, not a new grant.
        Failure leaves a non-reusable target for inspection.
        """
        def check():
            if cancellation_token is not None:
                cancellation_token.raise_if_requested("tpe_journal_inheritance")

        check()
        snapshot = self.read()
        if snapshot["sha256"] != expected_sha256:
            raise ValueError("TPE inheritance source journal pin mismatch")
        next_tpe_event(snapshot["state"]["spec"], snapshot["state"]["history"],
                       cancellation_token=cancellation_token)
        target = TPEProposalJournal(directory, self.identity)
        target._owned_path()
        if target.directory == self.directory:
            raise ValueError("TPE journal inheritance requires a different directory")
        io_path(target.directory).mkdir(exist_ok=False)
        for index in range(snapshot["state"]["revision"] + 1):
            check()
            with io_path(self.directory / f"{index:04d}.json").open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("TPE inheritance revision exceeds byte budget")
            state = json.loads(raw, object_pairs_hook=_object)
            if _bytes(state) != raw:
                raise ValueError("TPE inheritance requires canonical committed revisions")
            target._publish(state)
        check()
        inherited = target.read()
        if inherited != snapshot or self.read() != snapshot:
            raise ValueError("TPE inheritance journal changed during copy")
        return {"identity": self.identity, "revision": snapshot["state"]["revision"],
                "sha256": snapshot["sha256"], "historical_reserved_epochs": snapshot["state"]["epoch_budget"]["reserved"],
                "recovery_authorized": False}
