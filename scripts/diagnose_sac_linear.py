"""Inspect a frozen offline SAC policy on train and validation initial states only."""

import argparse
import io
import json
import math
from pathlib import Path

import numpy as np

from scripts.diagnose_frozen_benchmarks import pinned, session
from scripts.run_sac_linear_benchmark import ACTION_COST, feedback_gains, write_json

POLICY_SHA = "4979ea1926b4a74766aef1063b7453f594cb42187db170a56d2fe6789250989a"
ENV_SHA = "cf56feaf3bbc13757a6ba7a791c7ce643607fd9c78d60db940e170e989f59a2f"
CARD_SHA = "af348815f288c13e4be01a755c07cc9715367fe6dd0829e5d9793d17f76d3484"
JOB = "5217ec1d2c1c"
SATURATION = .95
EPSILON = 1e-7


def action_effect(state, action, a, b):
    natural = a * state
    effect = b * action
    direction = natural * effect
    if abs(natural) <= EPSILON or abs(effect) <= EPSILON:
        relation = "neutral"
    else:
        relation = "opposes" if direction < 0 else "reinforces"
    change = abs(natural + effect) - abs(natural)
    return relation, change > EPSILON


def inspect(env, initial_states, horizon, action):
    from dsnnml.training.sac_offline import transition

    a, b = (float(env[key][0, 0]) for key in ("A", "B"))
    rows = []
    for initial in initial_states:
        counts = dict(opposes=0, reinforces=0, neutral=0, near_saturation=0, worsens_one_step=0)
        state, total, stopped = initial.copy(), 0., False
        abs_actions = []
        for step in range(horizon):
            output = np.asarray(action(state, step), dtype=np.float32)
            next_state, reward, stopped = transition(env, state, output)
            relation, worsens = action_effect(float(state[0]), float(output[0]), a, b)
            counts[relation] += 1
            abs_actions.append(abs(float(output[0])))
            counts["near_saturation"] += int(abs_actions[-1] >= SATURATION)
            counts["worsens_one_step"] += int(worsens)
            state, total = next_state, total + reward
            if stopped:
                break
        rows.append(dict(initial=float(initial[0]), return_=total, steps=len(abs_actions), safety_stop=stopped,
                         peak_abs_action=max(abs_actions), mean_abs_action=float(np.mean(abs_actions)), **counts))
    steps = sum(r["steps"] for r in rows)
    fractions = {k: sum(r[k] for r in rows) / steps for k in counts}
    by_sign = {name: float(np.mean([r["return_"] for r in rows if test(r["initial"])]))
               for name, test in (("positive", lambda v: v > 0), ("negative", lambda v: v < 0))}
    return dict(episode_count=len(rows), steps=steps, safety_stops=sum(r["safety_stop"] for r in rows),
                mean_return=float(np.mean([r["return_"] for r in rows])), mean_return_by_initial_sign=by_sign,
                fractions=fractions, max_abs_action=max(r["peak_abs_action"] for r in rows), rows=rows)


def run(workspace, output):
    import onnx  # noqa: F401 -- native initialization order before simulator imports torch

    card = json.loads(pinned(workspace / f"runs/{JOB}/card.json", CARD_SHA))
    training = card["training"]
    horizon = training["parameters"]["horizon"]
    history = training["history"]
    selected = max(history, key=lambda row: (row["mean_return"], -row["episode"]))
    if training["best_episode"] != selected["episode"] or training["test_used_for_selection"] is not False:
        raise ValueError("benchmark card has an unexpected checkpoint-selection policy")
    with np.load(io.BytesIO(pinned(workspace / "environment.npz", ENV_SHA)), allow_pickle=False) as data:
        env = {k: data[k] for k in ("A", "B", "train_initial_states", "validation_initial_states")}
    model = session(pinned(workspace / "policy.onnx", POLICY_SHA))
    gains = feedback_gains(float(env["A"][0, 0]), float(env["B"][0, 0]), horizon)

    def policy(state, _step):
        action, = model.run(["action"], {"state": state.reshape(1, -1)})
        if action.shape != (1, 1):
            raise ValueError("unexpected SAC action shape")
        return action[0]

    comparisons = {}
    for split in ("train", "validation"):
        initials = env[split + "_initial_states"]
        strategies = {"sac": policy, "zero": lambda s, _: np.zeros_like(s),
                      "clipped_feedback": lambda s, t: np.clip(-gains[t] * s, -1., 1.)}
        comparisons[split] = {k: inspect(env, initials, horizon, strategy) for k, strategy in strategies.items()}
    actual = comparisons["validation"]["sac"]
    if (not math.isclose(actual["mean_return"], selected["mean_return"], rel_tol=1e-5, abs_tol=1e-6)
            or actual["episode_count"] != selected["episodes"] or actual["safety_stops"] != selected["safety_stops"]):
        raise ValueError("frozen ONNX validation rollouts do not match the selected card row")
    output.mkdir(parents=True, exist_ok=False)
    report = output / "diagnostic.json"
    write_json(report, dict(scope="offline_scalar_simulation_train_and_validation_only", job_id=JOB,
        policy_sha256=POLICY_SHA, environment_sha256=ENV_SHA, horizon=horizon, action_cost=ACTION_COST,
        saturation_abs_threshold=SATURATION, selected_episode=selected["episode"], validation_history=history,
        comparisons=comparisons, test_initial_states_scored=False, trained=False, production_approved=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.workspace, args.output))
