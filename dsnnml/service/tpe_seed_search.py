"""Internal serial multi-seed search ledger. No training/retry authorization.

Only one trusted owner may advance this search. Completed candidate ledgers are
pinned; pending reservations survive reopen and are never new training permits.
"""

import copy
import hashlib
import json
import re

from dsnnml._paths import io_path
from dsnnml.service.tpe_journal import MAX_BYTES, MAX_REVISIONS, TPEProposalJournal, _bytes, _object
from dsnnml.service.tpe_seed_journal import TPESeedJournal
from dsnnml.training.tpe_replay import next_tpe_event
from dsnnml.training.tpe_seed_observation import seeded_tpe_observation


class TPESeedSearch:
    def __init__(self, directory, identity, spec, repetitions, *, epochs, max_reserved_epochs):
        self._storage = TPEProposalJournal(directory, identity)
        self.contract = copy.deepcopy(dict(spec=spec, repetitions=repetitions, epochs=epochs,
                                           max_reserved_epochs=max_reserved_epochs))
        first = next_tpe_event(spec, [])["event"]
        seeded_tpe_observation(history=[first], observations=[], **self.contract)

    def initialize(self):
        self._storage._owned_path()
        io_path(self._storage.directory).mkdir(exist_ok=False)
        state = dict(version="tpe-seed-search-v1", identity=self._storage.identity,
                     contract=self.contract, revision=0, previous_sha256=None, history=[], completed=[])
        self._storage._publish(state)
        return self.read()

    def _candidate(self, history, prior):
        number = history[-1]["number"]
        directory = self._storage.directory.parent / f"candidate-{number:03d}" / "seeds"
        return TPESeedJournal(directory, self._storage.identity, history=history,
                              prior_reserved_epochs=prior, **self.contract)

    def _validate(self, state):
        if (not isinstance(state, dict) or set(state) != {"version", "identity", "contract",
                "revision", "previous_sha256", "history", "completed"}
                or state["version"] != "tpe-seed-search-v1" or state["identity"] != self._storage.identity
                or _bytes(state["contract"]) != _bytes(self.contract)
                or not isinstance(state["completed"], list)):
            raise ValueError("seed search contract mismatch")
        decision = next_tpe_event(self.contract["spec"], state["history"])
        history, prior, count = state["history"], 0, 0
        for index, event in enumerate(history):
            if event["kind"] != "completed":
                continue
            if count >= len(state["completed"]):
                raise ValueError("missing completed seed ledger")
            pinned = state["completed"][count]
            pending = {**event, "kind": "pending", "value": None}
            candidate = self._candidate([*history[:index], pending], prior)
            snapshot = candidate.read()
            if (not isinstance(pinned, dict) or set(pinned) != {"number", "sha256"}
                    or type(pinned["number"]) is not int or pinned["number"] != event["number"]
                    or pinned["sha256"] != snapshot["sha256"]
                    or snapshot["plan"]["event"] != event):
                raise ValueError("seed search aggregate/pin mismatch")
            prior = snapshot["reserved_epochs"]
            count += 1
        if count != len(state["completed"]):
            raise ValueError("unexpected completed seed ledger")
        return prior, decision

    def read(self):
        """Validate revision chain and pinned candidate ledgers, not tensors."""
        self._storage._owned_path()
        files = []
        for path in io_path(self._storage.directory).iterdir():
            if (len(files) >= MAX_REVISIONS or path.is_symlink() or not path.is_file()
                    or re.fullmatch(r"[0-9]{4}\.json", path.name) is None):
                raise ValueError("invalid seed search directory")
            files.append(path)
        latest, previous = None, None
        for index, path in enumerate(sorted(files)):
            with path.open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES or path.name != f"{index:04d}.json":
                raise ValueError("invalid seed search revision")
            state = json.loads(raw, object_pairs_hook=_object)
            prior, decision = self._validate(state)
            if (_bytes(state) != raw or type(state["revision"]) is not int or state["revision"] != index
                    or state["previous_sha256"] != previous):
                raise ValueError("seed search chain mismatch")
            if latest is None:
                if state["history"] or state["completed"]:
                    raise ValueError("seed search must start empty")
            else:
                expected = next_tpe_event(self.contract["spec"], latest["history"])
                proposal = (expected["status"] == "append_event"
                            and state["history"] == [*latest["history"], expected["event"]]
                            and state["completed"] == latest["completed"])
                completion = (expected["status"] == "resume_pending"
                              and len(state["history"]) == len(latest["history"])
                              and state["history"][:-1] == latest["history"][:-1]
                              and state["history"][-1]["kind"] == "completed"
                              and {**state["history"][-1], "kind": "pending", "value": None} == expected["event"]
                              and len(state["completed"]) == len(latest["completed"]) + 1
                              and state["completed"][:-1] == latest["completed"])
                if not (proposal or completion):
                    raise ValueError("invalid seed search transition")
            latest, previous = state, hashlib.sha256(raw).hexdigest()
        if latest is None:
            raise ValueError("missing seed search ledger")
        reserved = prior
        if decision["status"] == "resume_pending":
            candidate = self._candidate(latest["history"], prior)
            if io_path(candidate._storage.directory).exists():
                reserved = candidate.read()["reserved_epochs"]
        return dict(state=latest, sha256=previous, completed_reserved_epochs=prior,
                    reserved_epochs=reserved, decision=decision)

    def verify(self, context_for_candidate_seed):
        snapshot = self.read()
        history, prior = snapshot["state"]["history"], 0
        for index, event in enumerate(history):
            if event["kind"] not in {"pending", "completed"}:
                continue
            pending = {**event, "kind": "pending", "value": None}
            candidate = self._candidate([*history[:index], pending], prior)
            if io_path(candidate._storage.directory).exists():
                result = candidate.verify(lambda seed: context_for_candidate_seed(candidate, seed))
                prior = result["reserved_epochs"]
        if self.read() != snapshot:
            raise ValueError("seed search changed during verification")
        return snapshot

    def candidate(self, context_for_candidate_seed):
        """Open the pending ledger with a derived, not caller-supplied, prior cost."""
        snapshot = self.verify(context_for_candidate_seed)
        if snapshot["decision"]["status"] != "resume_pending":
            raise ValueError("seed search requires pending candidate")
        candidate = self._candidate(snapshot["state"]["history"], snapshot["completed_reserved_epochs"])
        if not io_path(candidate._storage.directory).exists():
            candidate._storage._owned_path()
            io_path(candidate._storage.directory.parent).mkdir(exist_ok=False)
            candidate.initialize()
        return candidate

    def advance(self, expected_revision, context_for_candidate_seed, *, cancellation_token=None):
        """Commit a proposal or a fully verified aggregate; never fit a model."""
        snapshot = self.verify(context_for_candidate_seed)
        state, decision = snapshot["state"], snapshot["decision"]
        if type(expected_revision) is not int or expected_revision != state["revision"]:
            raise ValueError("stale seed search revision")
        updated = copy.deepcopy(state)
        if decision["status"] == "append_event":
            updated["history"].append(decision["event"])
        elif decision["status"] == "resume_pending":
            candidate = self.candidate(context_for_candidate_seed)
            result = candidate.verify(lambda seed: context_for_candidate_seed(candidate, seed))
            if result["plan"]["status"] != "completed":
                raise ValueError("seed candidate is incomplete")
            updated["history"][-1] = result["plan"]["event"]
            updated["completed"].append(dict(number=decision["event"]["number"], sha256=result["sha256"]))
        else:
            return snapshot
        if self.read() != snapshot:
            raise ValueError("seed search changed before commit")
        updated.update(revision=expected_revision + 1, previous_sha256=snapshot["sha256"])
        self._validate(updated)
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_seed_search_before_commit")
        self._storage._publish(updated)
        return self.read()
