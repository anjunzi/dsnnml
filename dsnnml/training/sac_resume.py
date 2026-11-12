"""Complete CPU episode state, distinct from a deterministic policy artifact.

All validation precedes installation. No file discovery, global checkpoint index,
model construction, optimizer step or global RNG change happens in validation.
"""

import hashlib
import json
import math
import re

import numpy as np
import torch

from dsnnml.training.temporal_candidate_resume import _same, _tensor, cpu_copy

SCHEMA = "sac-completed-episode-v2"
CUSTOM_SCHEMA = "sac-designed-completed-episode-v2"
STEP_SCHEMA = "sac-completed-step-v1"
CUSTOM_STEP_SCHEMA = "sac-designed-completed-step-v1"
NETWORKS = ("actor", "q1", "q2", "q1_t", "q2_t")
OPTIMIZERS = ("actor_opt", "q_opt", "alpha_opt")
ARRAYS = ("s", "a", "r", "s2", "done")


def recovery_context(environment, parameters, training_id):
    if not isinstance(training_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", training_id):
        raise ValueError("SAC recovery requires an owned training identity")
    digest = hashlib.sha256()
    for name, value in sorted(environment.items()):
        digest.update(json.dumps([name, list(value.shape)], separators=(",", ":")).encode())
        digest.update(value.astype("<f4", copy=False).tobytes(order="C"))
    context = dict(training_id=training_id, environment_sha256=digest.hexdigest(),
        parameters=cpu_copy(parameters), state_dim=environment["A"].shape[0], action_dim=environment["B"].shape[1],
        device="cpu", torch_version=str(torch.__version__), numpy_version=np.__version__,
        torch_threads=torch.get_num_threads())
    if parameters.get("checkpoint_interval_steps", 0):
        context["checkpoint_interval_steps"] = parameters["checkpoint_interval_steps"]
    return context


def snapshot(agent, buffer, rng, context, lengths, updates, history, best_episode, best, selected_weights=None,
             *, step_interval=0, progress=None, completed_steps=0):
    result = cpu_copy(dict(schema=SCHEMA, context=context, completed_episode=len(lengths),
        episode_lengths=list(lengths), updates=updates, history=history, best_episode=best_episode,
        best_state_dict=best, networks={key: getattr(agent, key).state_dict() for key in NETWORKS},
        log_alpha=agent.log_alpha, optimizers={key: getattr(agent, key).state_dict() for key in OPTIMIZERS},
        torch_rng_state=torch.get_rng_state(), numpy_rng_state=rng.bit_generator.state,
        replay=dict(capacity=buffer.capacity, size=buffer.size, ptr=buffer.ptr,
            **{key: torch.from_numpy(getattr(buffer, key)[:buffer.size].copy()) for key in ARRAYS})))
    result["selected_weights"] = cpu_copy(selected_weights)
    if "component_definition" in context["parameters"]:
        result["schema"] = CUSTOM_SCHEMA
    if step_interval:
        result.update(schema=CUSTOM_STEP_SCHEMA if "component_definition" in context["parameters"] else STEP_SCHEMA,
                      checkpoint_interval_steps=step_interval, completed_steps=completed_steps,
                      step_progress=cpu_copy(progress))
    return result


def _model_state(saved, expected):
    if not isinstance(saved, dict) or set(saved) != set(expected):
        raise ValueError("invalid SAC model state keys")
    if any(not _tensor(saved[key], value) for key, value in expected.items()):
        raise ValueError("invalid SAC model tensor")


def _optimizer(saved, optimizer, updates):
    groups = optimizer.state_dict()["param_groups"]
    if (not isinstance(saved, dict) or set(saved) != {"state", "param_groups"}
            or not _same(saved["param_groups"], groups) or not isinstance(saved["state"], dict)):
        raise ValueError("invalid SAC Adam settings")
    identifiers = groups[0]["params"]
    expected = set(identifiers) if updates else set()
    if set(saved["state"]) != expected or any(type(key) is not int for key in saved["state"]):
        raise ValueError("incomplete SAC Adam state")
    for identifier, parameter in zip(identifiers, optimizer.param_groups[0]["params"]):
        if not updates:
            continue
        state = saved["state"][identifier]
        if not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("invalid SAC Adam moments")
        if (not _tensor(state["step"], torch.tensor(0.)) or state["step"].item() != updates
                or not _tensor(state["exp_avg"], parameter) or not _tensor(state["exp_avg_sq"], parameter)
                or (state["exp_avg_sq"] < 0).any()):
            raise ValueError("invalid SAC Adam step or moment tensor")


def _replay(saved, buffer, lengths, environment, check):
    if not isinstance(saved, dict) or set(saved) != {"capacity", "size", "ptr", *ARRAYS}:
        raise ValueError("invalid SAC replay fields")
    size = sum(lengths)
    for name, expected in (("capacity", buffer.capacity), ("size", size), ("ptr", size % buffer.capacity)):
        if type(saved[name]) is not int or saved[name] != expected:
            raise ValueError("invalid SAC replay count/pointer")
    for name in ARRAYS:
        if not _tensor(saved[name], torch.from_numpy(getattr(buffer, name)[:size])):
            raise ValueError("invalid SAC replay tensor")
    arrays = {name: saved[name].numpy() for name in ARRAYS}
    if np.max(np.abs(arrays["a"])) > 1.000001:
        raise ValueError("SAC replay action out of bounds")
    from dsnnml.training.sac_offline import transition

    offset = 0
    for length in lengths:
        if not any(np.array_equal(arrays["s"][offset], row) for row in environment["train_initial_states"]):
            raise ValueError("SAC replay initial state mismatch")
        for i in range(offset, offset + length):
            check("sac_resume_replay")
            following, reward, terminal = transition(environment, arrays["s"][i], arrays["a"][i])
            if (not np.array_equal(following, arrays["s2"][i])
                    or arrays["r"][i, 0] != np.float32(reward) or arrays["done"][i, 0] != float(terminal)):
                raise ValueError("SAC replay transition mismatch")
            if i + 1 < offset + length and (terminal or not np.array_equal(following, arrays["s"][i + 1])):
                raise ValueError("SAC replay trajectory mismatch")
        offset += length


def validate_resume(payload, agent, buffer, context, environment, *, check, step_interval=0):
    keys = {"schema", "context", "completed_episode", "episode_lengths", "updates", "history", "best_episode",
            "best_state_dict", "networks", "log_alpha", "optimizers", "torch_rng_state", "numpy_rng_state", "replay",
            "selected_weights"}
    custom = "component_definition" in context["parameters"]
    schema = CUSTOM_SCHEMA if custom else SCHEMA
    if type(step_interval) is not int or step_interval < 0:
        raise ValueError("invalid SAC checkpoint step interval")
    if step_interval:
        if (context.get("device") != "cpu" or type(context.get("checkpoint_interval_steps")) is not int
                or context["checkpoint_interval_steps"] != step_interval):
            raise ValueError("SAC step recovery requires an explicit matching CPU context")
        keys |= {"completed_steps", "step_progress", "checkpoint_interval_steps"}
        schema = CUSTOM_STEP_SCHEMA if custom else STEP_SCHEMA
    if (not isinstance(payload, dict) or set(payload) != keys or payload["schema"] != schema
            or not _same(payload["context"], context)):
        raise ValueError("SAC recovery identity/configuration mismatch")
    p, episode, lengths = context["parameters"], payload["completed_episode"], payload["episode_lengths"]
    if (type(episode) is not int or not (0 if step_interval else 1) <= episode <= p["episodes"] or not isinstance(lengths, list)
            or len(lengths) != episode or any(type(v) is not int or not 1 <= v <= p["horizon"] for v in lengths)):
        raise ValueError("invalid SAC completed episode/lengths")
    partial = 0
    if step_interval:
        if (type(payload["checkpoint_interval_steps"]) is not int
                or payload["checkpoint_interval_steps"] != step_interval):
            raise ValueError("SAC checkpoint step interval differs")
        partial = payload["completed_steps"]
        progress = payload["step_progress"]
        if (type(partial) is not int or not 0 <= partial <= p["horizon"]
                or (episode == 0 and partial == 0) or (episode == p["episodes"] and partial)):
            raise ValueError("invalid SAC partial episode step count")
        if partial:
            if (not isinstance(progress, dict) or set(progress) != {"state", "terminal"}
                    or type(progress["terminal"]) is not bool
                    or not _tensor(progress["state"], torch.zeros(context["state_dim"]))):
                raise ValueError("invalid SAC partial simulator state")
        elif progress is not None:
            raise ValueError("SAC complete episode must not carry partial state")
    updates = max(0, sum(lengths) + partial - p["batch_size"] + 1)
    if type(payload["updates"]) is not int or payload["updates"] != updates:
        raise ValueError("invalid SAC update count")
    _replay(payload["replay"], buffer, lengths + ([partial] if partial else []), environment, check)
    if partial:
        if (not torch.equal(progress["state"], payload["replay"]["s2"][-1])
                or progress["terminal"] != bool(payload["replay"]["done"][-1, 0].item())):
            raise ValueError("SAC partial state differs from replay trajectory")
    offset = 0
    for length in lengths:
        offset += length
        if length < p["horizon"] and payload["replay"]["done"][offset - 1, 0].item() != 1:
            raise ValueError("SAC short episode requires safety termination")
    history = payload["history"]
    eligible = [i + 1 for i in range(episode) if sum(lengths[:i + 1]) >= p["batch_size"]]
    if not isinstance(history, list) or len(history) != len(eligible):
        raise ValueError("invalid SAC validation history")
    count = len(environment["validation_initial_states"])
    for number, row in zip(eligible, history):
        if (not isinstance(row, dict) or set(row) != {"episode", "mean_return", "safety_stops", "episodes"}
                or type(row["episode"]) is not int or row["episode"] != number
                or type(row["episodes"]) is not int or row["episodes"] != count
                or type(row["safety_stops"]) is not int or not 0 <= row["safety_stops"] <= count
                or type(row["mean_return"]) not in (float, int) or not math.isfinite(row["mean_return"])
                or row["mean_return"] > 0):
            raise ValueError("invalid SAC validation row")
    best_episode = max(history, key=lambda row: row["mean_return"])["episode"] if history else 0
    if type(payload["best_episode"]) is not int or payload["best_episode"] != best_episode:
        raise ValueError("SAC best episode mismatch")
    if not isinstance(payload["networks"], dict) or set(payload["networks"]) != set(NETWORKS):
        raise ValueError("SAC requires Actor, both Critics and both targets")
    for name in NETWORKS:
        _model_state(payload["networks"][name], getattr(agent, name).state_dict())
    if not _tensor(payload["log_alpha"], agent.log_alpha) or not torch.isfinite(payload["log_alpha"].exp()).all():
        raise ValueError("invalid SAC temperature")
    if not isinstance(payload["optimizers"], dict) or set(payload["optimizers"]) != set(OPTIMIZERS):
        raise ValueError("SAC requires all three Adam states")
    for name in OPTIMIZERS:
        _optimizer(payload["optimizers"][name], getattr(agent, name), updates)
    if history:
        expected = {"actor." + key: value for key, value in agent.actor.state_dict().items()}
        _model_state(payload["best_state_dict"], expected)
        if not partial and best_episode == episode and any(not torch.equal(value, payload["networks"]["actor"][key[6:]])
                for key, value in payload["best_state_dict"].items()):
            raise ValueError("SAC final best policy mismatch")
    elif payload["best_state_dict"] is not None:
        raise ValueError("SAC warmup cannot have a selected policy")
    if history:
        from dsnnml.training.sac_parent_weights import validate_selected_weights

        validate_selected_weights(payload["selected_weights"], agent, context, best_episode, payload["best_state_dict"])
        if not partial and best_episode == episode:
            selected = payload["selected_weights"]
            if (any(not torch.equal(value, payload["networks"][name][key])
                    for name, state in selected["networks"].items() for key, value in state.items())
                    or not torch.equal(selected["log_alpha"], payload["log_alpha"])):
                raise ValueError("SAC selected and current episode networks differ")
    elif payload["selected_weights"] is not None:
        raise ValueError("SAC warmup cannot have selected networks")
    if not _tensor(payload["torch_rng_state"], torch.get_rng_state()):
        raise ValueError("invalid SAC torch RNG")
    try:
        torch.Generator().set_state(payload["torch_rng_state"])
        state = payload["numpy_rng_state"]
        if (not isinstance(state, dict) or set(state) != {"bit_generator", "state", "has_uint32", "uinteger"}
                or state["bit_generator"] != "PCG64" or not isinstance(state["state"], dict)
                or set(state["state"]) != {"state", "inc"}
                or any(type(v) is not int or not 0 <= v < 2**128 for v in state["state"].values())
                or state["state"]["inc"] % 2 != 1 or type(state["has_uint32"]) is not int
                or state["has_uint32"] not in (0, 1) or type(state["uinteger"]) is not int
                or not 0 <= state["uinteger"] < 2**32):
            raise ValueError("invalid PCG64 state")
        np.random.PCG64().state = state
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError("invalid SAC random state") from exc


def restore(payload, agent, buffer, rng):
    """Install only a previously validated state into newly constructed objects."""
    for name in NETWORKS:
        getattr(agent, name).load_state_dict(payload["networks"][name])
    with torch.no_grad():
        agent.log_alpha.copy_(payload["log_alpha"])
    for name in OPTIMIZERS:
        getattr(agent, name).load_state_dict(payload["optimizers"][name])
    buffer.size, buffer.ptr = payload["replay"]["size"], payload["replay"]["ptr"]
    for name in ARRAYS:
        getattr(buffer, name)[:buffer.size] = payload["replay"][name].numpy()
    rng.bit_generator.state = payload["numpy_rng_state"]
    torch.set_rng_state(payload["torch_rng_state"])
