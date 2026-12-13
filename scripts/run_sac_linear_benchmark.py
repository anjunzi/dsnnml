"""Compare a frozen offline SAC policy against two controls in one scalar simulator."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = dict(episodes=8, horizon=16, batch_size=8, hidden=16, lr=.0003,
                  gamma=.99, tau=.005, seed=42)
ACTION_COST = .05
PROTOCOL = "sac-scalar-linear-v1"


def environment():
    return {k: np.asarray(v, dtype=np.float32) for k, v in dict(
        A=[[.95]], B=[[.15]],
        train_initial_states=[[-1.5], [-1.1], [-.7], [-.3], [.3], [.7], [1.1], [1.5]],
        validation_initial_states=[[-1.3], [-.9], [-.5], [.5], [.9], [1.3]],
        test_initial_states=[[-1.8], [-1.4], [-1.], [-.6], [-.2], [.2], [.6], [1.], [1.4], [1.8]],
    ).items()}


def feedback_gains(a, b, horizon):
    """Undiscounted finite-horizon LQR for this scalar cost, no terminal cost."""
    gains = [0.] * horizon
    p = 0.
    for step in reversed(range(horizon)):
        denominator = ACTION_COST + b * b * p
        gains[step] = a * b * p / denominator
        p = 1. + a * a * p * ACTION_COST / denominator
    return gains


def rollouts(env, split, horizon, action):
    from dsnnml.training.sac_offline import transition

    rows = []
    for initial in env[split + "_initial_states"]:
        state, total, stopped = initial.copy(), 0., False
        for step in range(horizon):
            state, reward, stopped = transition(env, state, action(state, step))
            total += reward
            if stopped:
                break
        rows.append(dict(initial=initial.tolist(), episode_return=total, steps=step + 1,
                         safety_stop=stopped, final_abs_state=float(np.max(np.abs(state)))))
    return dict(mean_return=float(np.mean([r["episode_return"] for r in rows])),
                episodes=len(rows), safety_stops=sum(r["safety_stop"] for r in rows), rows=rows)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(output, transport="in-process", *, device="cpu", initialization_policy="fresh"):
    import onnx
    import onnxruntime as ort

    from dsnnml.service.compute_device import ComputeDeviceRuntime
    from dsnnml.training.sac_offline import load_control_environment_bytes
    from scripts._smoke_http import smoke_client
    from scripts.verify_minimal_anomaly_dataset import _wait_terminal

    if initialization_policy not in ("fresh", "runtime_policy"):
        raise ValueError("unsupported SAC benchmark initialization policy")
    if initialization_policy == "fresh" and device != "cpu":
        raise ValueError("SAC fresh requires CPU; for a separate CUDA run explicitly use --initialization-policy runtime_policy")
    resolved = ComputeDeviceRuntime().resolve(device)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env_path = output / "environment.npz"
    np.savez_compressed(env_path, **environment())
    payload = env_path.read_bytes()
    digest = sha(payload)
    env = load_control_environment_bytes(payload)
    gains = feedback_gains(float(env["A"][0, 0]), float(env["B"][0, 0]), PARAMETERS["horizon"])
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol=PROTOCOL, environment_sha256=digest, parameters=PARAMETERS,
        device=resolved, initialization_policy=initialization_policy,
        A=env["A"].tolist(), B=env["B"].tolist(), action_bounds=[-1, 1], simulated_stop_abs_state=10,
        reward="-sum(state**2)-0.05*sum(action**2)", reporting="undiscounted episode return",
        checkpoint_selection="maximum validation mean_return, earliest tie", test_used_for_selection=False,
        baselines=["zero_action", "clipped_finite_horizon_lqr"], feedback_gains=gains,
        split_rows={k: len(env[k + "_initial_states"]) for k in ("train", "validation", "test")}))
    order = json.loads((ROOT / "sample_data/minimal_sac_simulation/production_order.local.json").read_bytes())
    order.update(name=PROTOCOL, device=resolved, initialization_policy=initialization_policy,
                 idempotency_key=PROTOCOL + "-" + sha(protocol.read_bytes())[:24],
                 delivery_options={"onnx_simplify": False, "fmu_readiness_check": False})
    order["recipe_snapshot"]["nodes"][0]["parameters"] = dict(PARAMETERS)
    order["data_bindings"]["model.environment"] = dict(
        artifact_id=PROTOCOL, version="v1-" + digest[:16], uri=env_path.as_uri(), checksum="sha256:" + digest,
        kind="dataset", format="npz", metadata=dict(contract_id="offline-control-v1", synthetic=True))
    write_json(output / "production_order.local.json", order)
    with smoke_client(output / "runs", 120., transport) as (client, _):
        preview = client.post("/production-orders/validate", json=order)
        if (preview.status_code != 200 or not preview.json()["valid"] or not preview.json()["submission_ready"]
                or preview.json()["resolved_device"] != resolved):
            raise RuntimeError(preview.text)
        submission = client.post("/production-orders", json=order)
        submission.raise_for_status()
        job_id = submission.json()["job_id"]
        status = _wait_terminal(client, job_id, 120.)
        if status["status"] != "succeeded":
            raise RuntimeError(f"SAC benchmark Run {job_id} failed: {status.get('error')}")
        if status["device"] != resolved:
            raise RuntimeError("SAC training device differs from preflight")
        model, card = (client.get(f"/jobs/{job_id}/{part}") for part in ("model", "card"))
        model.raise_for_status()
        card.raise_for_status()
        card = card.json()
        model = model.content
    onnx.checker.check_model(onnx.load_from_string(model))
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])

    def onnx_action(state, _step):
        batch, = session.run(["action"], {"state": state.reshape(1, -1)})
        if batch.shape != (1, 1):
            raise ValueError("unexpected SAC action shape")
        return batch[0]

    history = card["training"]["history"]
    selected = max(history, key=lambda row: (row["mean_return"], -row["episode"]))
    if (card["training"]["best_episode"] != selected["episode"] or card["training"]["updates"] <= 0
            or card["training"]["test_used_for_selection"] is not False
            or card["training"]["production_approved"] is not False or card["extra"]["auto_publish"] is not False
            or card["evaluation"]["source"] != "test_initial_states_only"):
        raise ValueError("SAC card does not match benchmark selection or release boundary")
    horizon = PARAMETERS["horizon"]
    validation = rollouts(env, "validation", horizon, onnx_action)
    results = dict(sac_onnx=rollouts(env, "test", horizon, onnx_action),
                   zero_action=rollouts(env, "test", horizon, lambda state, step: np.zeros_like(state)),
                   clipped_finite_horizon_lqr=rollouts(env, "test", horizon,
                       lambda state, step: np.clip(-gains[step] * state, -1., 1.)))
    for actual, expected in ((validation, selected), (results["sac_onnx"], card["evaluation"]["summary"])):
        if (not math.isclose(actual["mean_return"], expected["mean_return"], rel_tol=1e-5, abs_tol=1e-6)
                or any(actual[k] != expected[k] for k in ("episodes", "safety_stops"))):
            raise ValueError("ONNX rollout does not reproduce the SAC model card")
    with (output / "policy.onnx").open("xb") as file:
        file.write(model)
    destination = output / "comparison_report.json"
    write_json(destination, dict(protocol=PROTOCOL, protocol_sha256=sha(protocol.read_bytes()),
        requested_device=device, training_device=status["device"], inference_device="cpu",
        initialization_policy=initialization_policy,
        environment_sha256=digest, onnx_sha256=sha(model), transport=transport, job_id=job_id,
        selected_episode=selected["episode"], selected_validation_mean_return=selected["mean_return"],
        updates=card["training"]["updates"], comparison=results, scope="offline_synthetic_simulation_only",
        production_approved=False))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--transport", choices=("in-process", "http"), default="in-process")
    parser.add_argument("--device", default="cpu", help="cpu, cuda:N, cuda or gpu (training only)")
    parser.add_argument("--initialization-policy", choices=("fresh", "runtime_policy"), default="fresh",
                        help="CUDA requires an explicit runtime_policy run; never resumes the CPU benchmark")
    args = parser.parse_args()
    print(run(args.output, args.transport, device=args.device, initialization_policy=args.initialization_policy))
