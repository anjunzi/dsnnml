"""SAC in a data-defined discrete linear simulator, never on real equipment."""

import zipfile

import numpy as np
import torch
from torch import nn

from dsnnml.domain.sac_contract import sac_parameters
from dsnnml.models.drl.replay import ReplayBuffer
from dsnnml.models.drl.sac import SACAgent, SACConfig

ENV_ARRAYS = {"A", "B", "train_initial_states", "validation_initial_states", "test_initial_states"}


def load_control_environment(path):
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("SAC environment file exceeds size budget")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(ENV_ARRAYS) or set(names) != {key + ".npy" for key in ENV_ARRAYS}:
            raise ValueError("offline-control-v1 requires exact unique root NPY members")
        if sum(item.file_size for item in archive.infolist()) > 32 * 1024 * 1024:
            raise ValueError("SAC environment archive exceeds expanded budget")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != ENV_ARRAYS:
            raise ValueError("offline-control-v1 requires A, B and three initial-state splits")
        arrays = {}
        for key in archive.files:
            value = archive[key]
            if value.dtype.kind not in "fiu" or value.ndim != 2 or not value.size or not np.isfinite(value).all() or np.max(np.abs(value.astype(np.float64))) > 100:
                raise ValueError("invalid bounded control environment array: " + key)
            arrays[key] = value.astype(np.float32)
    a, b = arrays["A"], arrays["B"]
    n = a.shape[0]
    if not 1 <= n <= 16 or a.shape != (n, n) or b.shape[0] != n or not 1 <= b.shape[1] <= 16:
        raise ValueError("control matrices require 1..16 states/actions and consistent dimensions")
    if np.max(np.abs(np.linalg.eigvals(a.astype(np.float64)))) >= 1:
        raise ValueError("discrete control simulator A must be strictly stable")
    seen = set()
    for split in ("train", "validation", "test"):
        states = arrays[split + "_initial_states"]
        if states.shape[1] != n or not 1 <= len(states) <= 256 or np.max(np.abs(states)) > 2:
            raise ValueError("initial states require 1..256 rows with absolute value <=2")
        keys = {tuple(row.tolist()) for row in states}
        if len(keys) != len(states) or seen & keys:
            raise ValueError("initial-state splits must be unique and disjoint")
        seen |= keys
    return arrays


def transition(environment, state, action):
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (environment["B"].shape[1],) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1.000001:
        raise ValueError("SAC action must be finite and within [-1,1]")
    next_state = environment["A"] @ state + environment["B"] @ action
    terminal = bool(np.max(np.abs(next_state)) >= 10)
    reward = -float(np.square(state.astype(np.float64)).sum() + .05 * np.square(action.astype(np.float64)).sum())
    return np.clip(next_state, -10, 10), reward, terminal


class DeterministicSACPolicy(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, state):
        mean, _ = self.actor(state)
        return torch.tanh(mean)


def evaluate_policy(policy, environment, split, horizon, check=lambda point: None):
    returns, safety_stops = [], 0
    device = next(policy.parameters()).device
    with torch.no_grad():
        for initial in environment[split + "_initial_states"]:
            state, total = initial.copy(), 0.
            for _ in range(horizon):
                check("sac_evaluate_" + split)
                action = policy(torch.from_numpy(state).reshape(1, -1).to(device)).cpu().numpy()[0]
                state, reward, terminal = transition(environment, state, action)
                total += reward
                if terminal:
                    safety_stops += 1
                    break
            returns.append(total)
    return {"mean_return": float(np.mean(returns)), "safety_stops": safety_stops, "episodes": len(returns)}


def fit_sac(environment, raw, *, device="cpu", check=lambda point: None):
    p = sac_parameters(raw)
    selected = torch.device(device)
    devices = [] if selected.type == "cpu" else [selected.index or 0]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(p["seed"])
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(p["seed"])
        agent = SACAgent(SACConfig(state_dim=environment["A"].shape[0], action_dim=environment["B"].shape[1],
            hidden=p["hidden"], gamma=p["gamma"], tau=p["tau"], lr=p["lr"], device=device))
        buffer = ReplayBuffer(p["episodes"] * p["horizon"], agent.config.state_dim, agent.config.action_dim)
        rng = np.random.default_rng(p["seed"])
        policy = DeterministicSACPolicy(agent.actor)
        history, best, updates = [], None, 0
        best_return, best_episode = -float("inf"), 0
        for episode in range(1, p["episodes"] + 1):
            state = environment["train_initial_states"][rng.integers(len(environment["train_initial_states"]))].copy()
            for _ in range(p["horizon"]):
                check("sac_train_step")
                action = rng.uniform(-1, 1, agent.config.action_dim).astype(np.float32) if len(buffer) < p["batch_size"] else agent.select_action(state).cpu().numpy()
                next_state, reward, terminal = transition(environment, state, action)
                # Horizon is truncation of a continuing task, not a terminal state.
                buffer.add(state, action, reward, next_state, terminal)
                state = next_state
                if len(buffer) >= p["batch_size"]:
                    metrics = agent.update(buffer.sample(p["batch_size"], rng))
                    if not all(np.isfinite(v) for v in metrics.values()):
                        raise ValueError("nonfinite SAC update")
                    updates += 1
                if terminal:
                    break
            if not updates:
                continue
            validation = evaluate_policy(policy, environment, "validation", p["horizon"], check)
            history.append({"episode": episode, **validation})
            if best is None or validation["mean_return"] > best_return:
                best_return, best_episode = validation["mean_return"], episode
                best = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
        if not updates:
            raise ValueError("simulation ended before any SAC update; no policy delivery")
        policy.load_state_dict(best)
        policy.cpu().eval()
    test = evaluate_policy(policy, environment, "test", p["horizon"], check)
    return policy, {"mode": "offline_simulation", "parameters": p, "history": history, "best_episode": best_episode,
        "updates": updates, "test": test, "resume_supported": False, "production_approved": False,
        "environment_contract": "offline-control-v1", "test_used_for_selection": False}
