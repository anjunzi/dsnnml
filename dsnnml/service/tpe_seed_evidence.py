"""Owned seed checkpoint adapter; no reservation, persistence or training."""

import hashlib
import re
from pathlib import Path

from dsnnml.service.tpe_cnn_evidence import cnn_progress, validate_receipt
from dsnnml.training.tpe_replay import _encoded
from dsnnml.training.tpe_seed_observation import seeded_tpe_observation


def seed_search_identity(search_identity, observation_identity):
    """Bind the maintainer-owned search/data identity to the frozen seed policy."""
    if any(not isinstance(v, str) or re.fullmatch("[0-9a-f]{64}", v) is None
           for v in (search_identity, observation_identity)):
        raise ValueError("seed evidence requires trusted SHA-256 identities")
    return hashlib.sha256(_encoded({"contract": "tpe-cnn-seed-evidence-v1",
                                   "search": search_identity, "observation": observation_identity}).encode()).hexdigest()


def cnn_seed_completion(search_identity, spec, history, repetitions, observations, context, attempt,
                        *, epochs, max_reserved_epochs):
    """Extract next seed's score through the existing completed-only validator.

    The owner supplies authenticated preceding observations. Each seed owns
    seed-<uint32>/trial-<suggestion+1>; the context fingerprint binds the trusted
    search, frozen seed policy, suggestion and all prepared training parameters.
    No client score is accepted. Returned bytes/digest still need durable commit.
    """
    plan = seeded_tpe_observation(spec, history, repetitions, observations,
                                  epochs=epochs, max_reserved_epochs=max_reserved_epochs)
    if plan["status"] != "pending":
        raise ValueError("all seed observations are already complete")
    seed = plan["next_seed"]
    if (type(context.parameters.get("seed")) is not int or context.parameters["seed"] != seed
            or type(context.parameters.get("epochs")) is not int or context.parameters["epochs"] != epochs):
        raise ValueError("seed completion parameters differ from frozen policy")
    identity = seed_search_identity(search_identity, plan["identity"])
    root = Path(attempt).absolute() / f"seed-{seed:010d}"
    event = history[-1]
    evidence = cnn_progress(identity, event, context, root)
    progress = evidence["progress"]
    if progress["completed_epoch"] != epochs or progress["completed_batches"] != 0:
        raise ValueError("seed completion requires a completed checkpoint")
    receipt = {"record": {"trial": event["number"] + 1,
                           "parameters": evidence["candidate"]["parameters"],
                           **{key: progress[key] for key in ("best_epoch", "best_val_loss", "trainable_parameter_count")}},
               "checkpoint": evidence["checkpoint"], "fingerprint": evidence["candidate"]["fingerprint"]}
    validate_receipt(identity, event, receipt)
    digest = hashlib.sha256(_encoded(receipt).encode()).hexdigest()
    observation = {"identity": plan["identity"], "seed": seed,
                   "value": receipt["record"]["best_val_loss"], "evidence_sha256": digest}
    updated = seeded_tpe_observation(spec, history, repetitions, [*observations, observation],
                                     epochs=epochs, max_reserved_epochs=max_reserved_epochs)
    return {"search_identity": identity, "receipt": receipt, "observation": observation, "plan": updated}
