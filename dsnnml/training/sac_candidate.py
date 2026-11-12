"""Internal CPU candidate initialization; HTTP authority remains a separate gate.

Inputs are loaded, validated service arrays and a pinned parent artifact, not
external uploads. Numerical identity does not prove physical variable semantics.
"""

import re

import numpy as np
import torch

from dsnnml.domain.sac_contract import sac_parameters
from dsnnml.models.drl.sac import SACAgent, SACConfig
from dsnnml.training.sac_parent_weights import validate_selected_weights
from dsnnml.training.sac_resume import NETWORKS, recovery_context
from dsnnml.training.temporal_candidate_resume import _same


def validate_initialization(identity, training_id):
    """Validate bounded direct lineage, not recursive ancestry or service authority."""
    keys = {"contract", "parent_training_id", "parent_weights_sha256",
            "parent_selected_episode", "parent_environment_sha256"}
    if (not isinstance(identity, dict) or set(identity) != keys
            or identity.get("contract") != "sac-candidate-initialization-v1"):
        raise ValueError("invalid SAC candidate initialization contract")
    owner = identity["parent_training_id"]
    episode = identity["parent_selected_episode"]
    if (not isinstance(owner, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", owner)
            or owner == training_id or type(episode) is not int or episode < 1):
        raise ValueError("invalid SAC candidate direct parent identity")
    for key in ("parent_weights_sha256", "parent_environment_sha256"):
        if not isinstance(identity[key], str) or not re.fullmatch(r"[0-9a-f]{64}", identity[key]):
            raise ValueError("invalid SAC candidate direct parent digest")
    return dict(identity)


def validate_candidate(source, agent, environment, context):
    """Check before installing anything; return immutable scalar parent identity."""
    if not isinstance(source, dict) or set(source) != {"weights", "context", "policy_state", "environment"}:
        raise ValueError("SAC candidate requires exact pinned parent inputs")
    parent = source["context"]
    if (not isinstance(parent, dict)
            or parent.get("training_id") == context["training_id"]):
        raise ValueError("SAC candidate requires an independent parent order")
    parameters = sac_parameters(parent.get("parameters"))
    expected = recovery_context(source["environment"], parameters, parent.get("training_id"))
    if "candidate" in parent:
        expected["candidate"] = validate_initialization(parent["candidate"], parent["training_id"])
    if not _same(expected, parent):
        raise ValueError("SAC parent environment/runtime identity mismatch")
    current = context["parameters"]
    if (agent.config.device != "cpu" or context["device"] != "cpu"
            or not _same(current.get("component_definition"), parameters.get("component_definition"))
            or not _same(current.get("hidden"), parameters.get("hidden"))
            or any(current[key] != parameters[key] for key in ("gamma", "tau"))):
        raise ValueError("SAC candidate definition/gamma/tau must remain frozen")
    for key in ("A", "B"):
        if not np.array_equal(environment[key], source["environment"][key]):
            raise ValueError("SAC candidate dynamics must remain frozen")
    old_rows = {tuple(row.tolist()) for split in ("train", "validation", "test")
                for row in source["environment"][split + "_initial_states"]}
    new_rows = []
    for split in ("train", "validation", "test"):
        states = environment[split + "_initial_states"]
        if (states.ndim != 2 or states.shape[1] != context["state_dim"]
                or not 1 <= len(states) <= 256 or not np.isfinite(states).all() or np.max(np.abs(states)) > 2):
            raise ValueError("invalid SAC candidate initial states")
        new_rows.extend(tuple(row.tolist()) for row in states)
    if len(set(new_rows)) != len(new_rows) or old_rows & set(new_rows):
        raise ValueError("SAC candidate splits must be disjoint from each other and direct parent")
    # Validate using the parent's optimizer configuration, not the candidate LR.
    # Construction has no updates and must not consume the candidate RNG stream.
    with torch.random.fork_rng(devices=[]):
        reference = SACAgent(SACConfig(parent["state_dim"], parent["action_dim"], hidden=parameters.get("hidden"),
            gamma=parameters["gamma"], tau=parameters["tau"], lr=parameters["lr"],
            component_definition=parameters.get("component_definition")))
    weights = source["weights"]
    episode = weights.get("selected_episode") if isinstance(weights, dict) else None
    validate_selected_weights(weights, reference, parent, episode, source["policy_state"])
    return dict(contract="sac-candidate-initialization-v1", parent_training_id=parent["training_id"],
                parent_weights_sha256=weights["content_sha256"], parent_selected_episode=episode,
                parent_environment_sha256=parent["environment_sha256"])


def initialize_candidate(agent, source):
    """Install already validated network weights into a newly created learner."""
    if any(getattr(agent, name).state for name in ("actor_opt", "q_opt", "alpha_opt")):
        raise ValueError("SAC candidate cannot initialize an existing optimizer")
    for name in NETWORKS:
        getattr(agent, name).load_state_dict(source["weights"]["networks"][name], strict=True)
    with torch.no_grad():
        agent.log_alpha.copy_(source["weights"]["log_alpha"])
