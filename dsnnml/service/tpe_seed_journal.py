"""One pending candidate's owned seed ledger; not cross-Run recovery authority.

The caller pins prior_reserved_epochs from the search's cumulative ledger. A
reopened reservation never permits another training attempt. Replay reservations
and cross-Run source authority remain the responsibility of the search owner.
"""

import copy
import hashlib
import json
import re

from dsnnml._paths import io_path
from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint, cnn_candidate, validate_receipt
from dsnnml.service.tpe_journal import MAX_BYTES, TPEProposalJournal, _bytes, _object
from dsnnml.service.tpe_seed_evidence import cnn_seed_completion, seed_search_identity
from dsnnml.training.tpe_seed_observation import seeded_tpe_observation


class TPESeedJournal:
    def __init__(self, directory, search_identity, spec, history, repetitions, *, epochs,
                 max_reserved_epochs, prior_reserved_epochs=0):
        self._storage = TPEProposalJournal(directory, search_identity)
        self.contract = copy.deepcopy(dict(spec=spec, history=history, repetitions=repetitions,
                                           epochs=epochs, max_reserved_epochs=max_reserved_epochs))
        plan = self._plan([])
        self.seed_identity = seed_search_identity(search_identity, plan["identity"])
        if (type(prior_reserved_epochs) is not int or not 0 <= prior_reserved_epochs <= max_reserved_epochs):
            raise ValueError("invalid prior seed epoch reservation")
        self.prior = prior_reserved_epochs

    def _plan(self, rows):
        return seeded_tpe_observation(observations=rows, **self.contract)

    def initialize(self):
        self._storage._owned_path()
        io_path(self._storage.directory).mkdir(exist_ok=False)
        state = dict(version="tpe-seed-journal-v1", identity=self._storage.identity,
                     contract=self.contract, prior_reserved_epochs=self.prior,
                     revision=0, previous_sha256=None, reservations=[], receipts=[], observations=[])
        self._storage._publish(state)
        return self.read()

    def _validate(self, state):
        if (not isinstance(state, dict) or set(state) != {"version", "identity", "contract",
                "prior_reserved_epochs", "revision", "previous_sha256", "reservations", "receipts", "observations"}
                or state["version"] != "tpe-seed-journal-v1"
                or state["identity"] != self._storage.identity
                or _bytes(state["contract"]) != _bytes(self.contract)
                or type(state["prior_reserved_epochs"]) is not int or state["prior_reserved_epochs"] != self.prior):
            raise ValueError("seed journal frozen contract mismatch")
        rows, receipts, reservations = (state[k] for k in ("observations", "receipts", "reservations"))
        if any(not isinstance(v, list) for v in (rows, receipts, reservations)):
            raise ValueError("invalid seed ledger lists")
        self._plan(rows)
        if len(receipts) != len(rows) or not len(rows) <= len(reservations) <= len(rows) + 1:
            raise ValueError("seed receipt/reservation count mismatch")
        seeds = self.contract["repetitions"]["training_seeds"]
        if len(reservations) > len(seeds) or self.prior + len(reservations) * self.contract["epochs"] > self.contract["max_reserved_epochs"]:
            raise ValueError("seed cumulative epoch budget exceeded")
        event = self.contract["history"][-1]
        for index, reservation in enumerate(reservations):
            if not isinstance(reservation, dict) or set(reservation) != {"number", "parameters", "fingerprint"}:
                raise ValueError("invalid seed reservation")
            p = reservation["parameters"]
            if (type(reservation["number"]) is not int or reservation["number"] != event["number"]
                    or not isinstance(p, dict) or type(p.get("seed")) is not int or p["seed"] != seeds[index]
                    or type(p.get("epochs")) is not int or p["epochs"] != self.contract["epochs"]
                    or reservation["fingerprint"] != candidate_fingerprint(self.seed_identity, event, p)
                    or any(k not in p or _bytes(p[k]) != _bytes(v) for k, v in event["params"].items())):
                raise ValueError("seed reservation identity mismatch")
            if index < len(rows):
                receipt, row = receipts[index], rows[index]
                validate_receipt(self.seed_identity, event, receipt)
                if (receipt["fingerprint"] != reservation["fingerprint"]
                        or _bytes(receipt["record"]["parameters"]) != _bytes(p)
                        or row["value"] != receipt["record"]["best_val_loss"]
                        or row["evidence_sha256"] != hashlib.sha256(_bytes(receipt)).hexdigest()):
                    raise ValueError("seed receipt differs from reservation or score")

    def read(self):
        """Verify canonical chain and relationships, not underlying checkpoints."""
        self._storage._owned_path()
        files = []
        for path in io_path(self._storage.directory).iterdir():
            if len(files) >= 33 or path.is_symlink() or not path.is_file():
                raise ValueError("invalid seed journal directory")
            if not re.fullmatch(r"[0-9]{4}\.json", path.name):
                raise ValueError("unexpected seed journal entry")
            files.append(path)
        previous, latest = None, None
        for index, path in enumerate(sorted(files)):
            with path.open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES or path.name != f"{index:04d}.json":
                raise ValueError("invalid seed revision size/order")
            state = json.loads(raw, object_pairs_hook=_object)
            self._validate(state)
            if (_bytes(state) != raw or type(state["revision"]) is not int
                    or state["revision"] != index or state["previous_sha256"] != previous):
                raise ValueError("seed revision chain mismatch")
            if index == 0:
                if any(state[k] for k in ("reservations", "receipts", "observations")):
                    raise ValueError("seed journal must start empty")
            else:
                r, c, o = (state[k] for k in ("reservations", "receipts", "observations"))
                old_r, old_c, old_o = (latest[k] for k in ("reservations", "receipts", "observations"))
                reserve = len(r) == len(old_r) + 1 and r[:-1] == old_r and c == old_c and o == old_o
                complete = r == old_r and len(c) == len(old_c) + 1 and c[:-1] == old_c and len(o) == len(old_o) + 1 and o[:-1] == old_o
                if not (reserve or complete):
                    raise ValueError("invalid seed journal transition")
            previous, latest = hashlib.sha256(raw).hexdigest(), state
        if latest is None:
            raise ValueError("missing seed journal")
        return {"state": latest, "sha256": previous,
                "reserved_epochs": self.prior + len(latest["reservations"]) * self.contract["epochs"],
                "plan": self._plan(latest["observations"])}

    def verify(self, context_for_seed):
        """Revalidate every committed checkpoint using maintainer-owned contexts."""
        snapshot = self.read()
        state = snapshot["state"]
        for index, row in enumerate(state["observations"]):
            result = cnn_seed_completion(self._storage.identity, observations=state["observations"][:index],
                context=context_for_seed(row["seed"]), attempt=self._storage.directory.parent, **self.contract)
            if result["observation"] != row or result["receipt"] != state["receipts"][index]:
                raise ValueError("committed seed checkpoint changed")
        if self.read() != snapshot:
            raise ValueError("seed journal changed during verification")
        return snapshot

    def advance(self, expected_revision, context_for_seed, *, complete=False):
        """Reserve next seed once, or validate/commit its completed checkpoint."""
        if type(complete) is not bool:
            raise ValueError("complete must be boolean")
        snapshot = self.verify(context_for_seed)
        state, plan = snapshot["state"], snapshot["plan"]
        if type(expected_revision) is not int or expected_revision != state["revision"]:
            raise ValueError("stale seed journal revision")
        if plan["status"] != "pending":
            raise ValueError("seed candidate already completed")
        seed = plan["next_seed"]
        context = context_for_seed(seed)
        candidate = cnn_candidate(self.seed_identity, self.contract["history"][-1], context,
                                   self._storage.directory.parent / f"seed-{seed:010d}")
        updated = copy.deepcopy(state)
        if complete:
            if len(state["reservations"]) != len(state["observations"]) + 1 or candidate != state["reservations"][-1]:
                raise ValueError("seed completion requires matching reservation")
            result = cnn_seed_completion(self._storage.identity, observations=state["observations"],
                context=context, attempt=self._storage.directory.parent, **self.contract)
            updated["receipts"].append(result["receipt"])
            updated["observations"].append(result["observation"])
        else:
            if len(state["reservations"]) != len(state["observations"]):
                raise ValueError("seed already reserved; verified recovery required")
            if any(io_path(context.runtime.local_workspace()).iterdir()):
                raise ValueError("initial seed reservation requires empty workspace")
            updated["reservations"].append(candidate)
        updated.update(revision=expected_revision + 1, previous_sha256=snapshot["sha256"])
        self._validate(updated)
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested("tpe_seed_before_commit")
        self._storage._publish(updated)
        return self.read()
