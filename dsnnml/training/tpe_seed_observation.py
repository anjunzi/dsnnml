"""Internal serial seed aggregation; no persistence, training or authorization.

The owner must authenticate each evidence digest against a committed checkpoint,
persist seed receipts and atomically commit the completed event exactly once.
This pure function cannot prove receipt provenance or enforce a durable budget.
"""

import copy
import hashlib
import math
import re

from dsnnml.domain.cnn_search_repetitions import validate_repetitions
from dsnnml.training.seeded_hpo import _statistics
from dsnnml.training.tpe_replay import _encoded, next_tpe_event


def seeded_tpe_observation(spec, history, repetitions, observations, *, epochs, max_reserved_epochs):
    """Plan the next ordered seed or aggregate one pending TPE candidate.

    All candidates use the same ordered seeds. Failed seeds must be recovered,
    never dropped or replaced. Duplicate suggestions have no seed evaluations.
    The identity freezes search, candidate, seed policy and epoch budget; it is
    additional to (not a replacement for) the existing order/run fingerprint.
    max_evaluations counts candidate/seed slots, not retries or epoch reservations.
    """
    if type(epochs) is not int or not 1 <= epochs <= 256:
        raise ValueError("invalid seeded TPE epochs")
    if type(max_reserved_epochs) is not int or not 1 <= max_reserved_epochs <= 256:
        raise ValueError("invalid seeded TPE epoch budget")
    decision = next_tpe_event(spec, history)
    if decision["status"] != "resume_pending":
        raise ValueError("seed observations require a durably pending TPE event")
    seeds = validate_repetitions(repetitions, spec["max_trials"], epochs)
    required_epochs = spec["max_trials"] * len(seeds) * epochs
    if required_epochs > max_reserved_epochs:
        raise ValueError("seeded TPE plan exceeds epoch budget")
    event = decision["event"]
    identity = hashlib.sha256(_encoded({
        "version": "serial-tpe-seed-observation-v1", "spec": spec,
        "event_number": event["number"], "params": event["params"],
        "repetitions": repetitions, "epochs": epochs,
        "max_reserved_epochs": max_reserved_epochs,
    }).encode()).hexdigest()
    if not isinstance(observations, list) or len(observations) > len(seeds):
        raise ValueError("invalid seed observation count")
    values = []
    digests = set()
    for index, row in enumerate(observations):
        if not isinstance(row, dict) or set(row) != {"identity", "seed", "value", "evidence_sha256"}:
            raise ValueError("invalid seed observation fields")
        if row["identity"] != identity or type(row["seed"]) is not int or row["seed"] != seeds[index]:
            raise ValueError("seed observation identity/order mismatch")
        value, digest = row["value"], row["evidence_sha256"]
        if type(value) not in (int, float) or abs(value) > 1e308 or not math.isfinite(value):
            raise ValueError("invalid seed score")
        if not isinstance(digest, str) or re.fullmatch("[0-9a-f]{64}", digest) is None or digest in digests:
            raise ValueError("invalid or repeated seed evidence digest")
        digests.add(digest)
        values.append((value,))
    result = {"identity": identity, "status": "pending", "event": None,
              "next_seed": seeds[len(values)] if len(values) < len(seeds) else None,
              "delivery_seed": repetitions["delivery_seed"],
              "planned_evaluations": spec["max_trials"] * len(seeds),
              "planned_epochs": required_epochs, "observations": copy.deepcopy(observations)}
    if len(values) < len(seeds):
        return result
    means, deviations, worst = _statistics(values, ["minimize"])
    score = means[0] if repetitions["aggregation"] == "mean" else worst[0]
    result.update(status="completed", mean=means[0], population_std=deviations[0], worst=worst[0])
    result["event"] = {**event, "kind": "completed", "value": score}
    return result
