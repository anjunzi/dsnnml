"""Internal same-selection SAC weights contract, not a resume or admission grant.

Capture must be called synchronously when validation selects the winning episode,
before later updates. This module performs no IO, model construction or training.
The digest detects changed content; it is not a signature or provenance proof.
"""

import hashlib
import json
import re

import torch

from dsnnml.domain.sac_contract import sac_parameters
from dsnnml.training.sac_resume import NETWORKS
from dsnnml.training.temporal_candidate_resume import _same, _tensor, cpu_copy

SCHEMA = "sac-selected-network-weights-v1"


def _digest(payload):
    metadata = {key: payload[key] for key in ("schema", "context", "selected_episode")}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, ensure_ascii=False,
                                      separators=(",", ":"), allow_nan=False).encode("utf-8"))
    tensors = [(name + "." + key, value) for name in NETWORKS
               for key, value in sorted(payload["networks"][name].items())]
    tensors.append(("log_alpha", payload["log_alpha"]))
    for name, tensor in tensors:
        digest.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)],
                                 separators=(",", ":")).encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def capture_selected_weights(agent, context, selected_episode):
    """Copy all networks at one caller-owned selection point; never retain views."""
    payload = cpu_copy(dict(schema=SCHEMA, context=context, selected_episode=selected_episode,
                           networks={name: getattr(agent, name).state_dict() for name in NETWORKS},
                           log_alpha=agent.log_alpha))
    _validate_content(payload, agent, context, selected_episode)
    payload["content_sha256"] = _digest(payload)
    return payload


def _validate_content(payload, agent, context, selected_episode):
    definition = agent.config.component_definition
    if (agent.config.device != "cpu" or not isinstance(context, dict)
            or context.get("device") != "cpu"
            or not isinstance(context.get("training_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", context["training_id"])
            or not isinstance(context.get("environment_sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", context["environment_sha256"])
            or context.get("state_dim") != agent.config.state_dim
            or context.get("action_dim") != agent.config.action_dim
            or not isinstance(context.get("parameters"), dict)
            or not _same(context["parameters"].get("component_definition"), definition)):
        raise ValueError("selected SAC weights require an owned matching CPU architecture context")
    parameters = sac_parameters(context["parameters"])
    if (not _same(parameters, context["parameters"])
            or any(parameters[key] != getattr(agent.config, key) for key in ("gamma", "tau", "lr"))):
        raise ValueError("selected SAC parameters differ from the capturing agent")
    if definition is None and not _same(parameters["hidden"], agent.config.hidden):
        raise ValueError("selected preset SAC hidden width differs from the capturing agent")
    budget = context["parameters"].get("episodes")
    if (type(budget) is not int or type(selected_episode) is not int
            or not 1 <= selected_episode <= budget
            or payload.get("schema") != SCHEMA
            or type(payload.get("selected_episode")) is not int
            or payload["selected_episode"] != selected_episode
            or not _same(payload.get("context"), context)):
        raise ValueError("selected SAC weights identity/episode mismatch")
    networks = payload.get("networks")
    if not isinstance(networks, dict) or set(networks) != set(NETWORKS):
        raise ValueError("selected SAC weights require all five networks")
    for name in NETWORKS:
        saved, expected = networks[name], getattr(agent, name).state_dict()
        if not isinstance(saved, dict) or set(saved) != set(expected):
            raise ValueError("selected SAC network keys mismatch")
        if any(not _tensor(saved[key], value) or saved[key].dtype != torch.float32
               for key, value in expected.items()):
            raise ValueError("selected SAC network tensor mismatch")
    alpha = payload.get("log_alpha")
    if (not _tensor(alpha, agent.log_alpha) or alpha.dtype != torch.float32
            or not torch.isfinite(alpha.exp()).all() or not (alpha.exp() > 0).all()):
        raise ValueError("selected SAC temperature is invalid")


def validate_selected_weights(payload, agent, context, selected_episode, policy_state):
    """Validate against authoritative expectations, without installing any weights.

    The caller must independently bind context/episode/policy to a trusted parent
    stage. Shape validity and a self-consistent hash do not prove that binding.
    Optimizers, replay, RNG and training counters are intentionally absent.
    """
    if not isinstance(payload, dict) or set(payload) != {
            "schema", "context", "selected_episode", "networks", "log_alpha", "content_sha256"}:
        raise ValueError("invalid selected SAC weights fields")
    _validate_content(payload, agent, context, selected_episode)
    expected = {"actor." + key: value for key, value in payload["networks"]["actor"].items()}
    if (not isinstance(policy_state, dict) or set(policy_state) != set(expected)
            or any(not _tensor(policy_state[key], value) or not torch.equal(policy_state[key], value)
                   for key, value in expected.items())):
        raise ValueError("selected SAC Actor differs from delivered policy")
    if payload["content_sha256"] != _digest(payload):
        raise ValueError("selected SAC weights digest mismatch")
