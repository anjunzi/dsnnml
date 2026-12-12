"""Compare two SAC budgets on the original validation states and no real test states."""

import argparse
import io
import math
from pathlib import Path

import numpy as np

from scripts.diagnose_frozen_benchmarks import pinned
from scripts.diagnose_sac_linear import ENV_SHA, inspect
from scripts.run_sac_linear_benchmark import PARAMETERS, feedback_gains, sha, write_json

SEEDS = (42, 43, 44)
BUDGETS = (8, 32)
MIN_GAIN = .10


def budget_gate(rows, zero_return):
    if len(rows) != len(SEEDS) or {row["seed"] for row in rows} != set(SEEDS):
        raise ValueError("SAC budget requires all preregistered seeds exactly once")
    if not math.isfinite(zero_return) or any(not math.isfinite(row["mean_return"]) for row in rows):
        raise ValueError("nonfinite SAC validation return")
    return all(row["mean_return"] - zero_return >= MIN_GAIN and row["safety_stops"] == 0 for row in rows)


def run(workspace, output):
    import onnx  # noqa: F401 -- native initialization order
    import torch

    from dsnnml.training.sac_offline import fit_sac

    with np.load(io.BytesIO(pinned(workspace / "environment.npz", ENV_SHA)), allow_pickle=False) as archive:
        env = {k: archive[k] for k in ("A", "B", "train_initial_states", "validation_initial_states")}
    # fit_sac evaluates this auxiliary array after the chosen validation checkpoint. Its result is discarded.
    env["test_initial_states"] = np.array([[-.1], [.1]], dtype=np.float32)
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="sac-budget-paired-seeds-v1", environment_sha256=ENV_SHA,
        fixed_parameters={k: v for k, v in PARAMETERS.items() if k not in {"seed", "episodes"}},
        budgets=BUDGETS, seeds=SEEDS, unchanged_training_algorithm=True,
        validation_gate=dict(min_gain_over_zero_each_seed=MIN_GAIN, max_simulated_safety_stops_each_seed=0),
        auxiliary_postfit_states=[-.1, .1], auxiliary_outcome_used=False, independent_initial_states_read=False))
    initials = env["validation_initial_states"]
    horizon = PARAMETERS["horizon"]
    gains = feedback_gains(float(env["A"][0, 0]), float(env["B"][0, 0]), horizon)
    zero = inspect(env, initials, horizon, lambda s, _: np.zeros_like(s))["mean_return"]
    feedback = inspect(env, initials, horizon, lambda s, t: np.clip(-gains[t] * s, -1., 1.))["mean_return"]
    results = {}
    torch.set_num_threads(1)
    for budget in BUDGETS:
        rows = []
        for seed in SEEDS:
            policy, report = fit_sac(env, dict(PARAMETERS, seed=seed, episodes=budget))

            def action(state, _step):
                with torch.no_grad():
                    return policy(torch.from_numpy(state).reshape(1, -1)).numpy()[0]

            measured = inspect(env, initials, horizon, action)
            best = max(report["history"], key=lambda row: (row["mean_return"], -row["episode"]))
            if (best["episode"] != report["best_episode"] or report["test_used_for_selection"] is not False
                    or not math.isclose(measured["mean_return"], best["mean_return"], abs_tol=1e-6)
                    or measured["safety_stops"] != best["safety_stops"]):
                raise ValueError("selected SAC policy does not reproduce its validation evidence")
            row = dict(seed=seed, best_episode=best["episode"], updates=report["updates"], history=report["history"],
                       **{k: measured[k] for k in ("mean_return", "safety_stops", "fractions", "mean_return_by_initial_sign")})
            rows.append(row)
            write_json(output / f"episodes-{budget}-seed-{seed}.json", row)
        returns = np.asarray([row["mean_return"] for row in rows])
        results[str(budget)] = dict(rows=rows, mean_return=float(returns.mean()), sample_sd=float(returns.std(ddof=1)),
            min_return=float(returns.min()), max_return=float(returns.max()), passed=budget_gate(rows, zero))
    gains_by_seed = [after["mean_return"] - before["mean_return"] for before, after in
                     zip(results[str(BUDGETS[0])]["rows"], results[str(BUDGETS[1])]["rows"])]
    report_path = output / "validation_report.json"
    write_json(report_path, dict(protocol_sha256=sha(protocol.read_bytes()), validation_states=len(initials),
        zero_action=zero, clipped_feedback=feedback, budgets=results, paired_extra_budget_gains=dict(zip(SEEDS, gains_by_seed)),
        eligible_budgets=[int(k) for k, result in results.items() if result["passed"]], independent_initial_states_scored=False,
        production_approved=False))
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.workspace, args.output))
