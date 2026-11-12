"""Internal numerical parent inspection, to be called inside a timed worker.

The caller supplies an authoritative immutable order and freshly checked file
observation. Neither is an authorization token. No training, ONNX execution,
weight installation, new Run, or dataset download happens here.
"""

import hashlib
import io
import json
import math
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.sac_contract import sac_parameters
from dsnnml.domain.sac_semantics import validate_control_semantics
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.parent_snapshot import _stage_snapshot_location
from dsnnml.service.sac_candidate_parent_contract import (
    candidate_parent_contract,
    check_candidate_initialization,
)


def inspect_sac_parent_numerical(root, order, observation):
    return _inspect(root, order, observation, return_source=False)


def load_sac_parent_source(root, order, observation):
    """Internal worker only: validated tensors/arrays, never an HTTP response."""
    return _inspect(root, order, observation, return_source=True)


def _selected_episode(report, parameters):
    """Validate a continuous validation suffix and feasible warmup budget."""
    history = report.get("history")
    if not isinstance(history, list) or not 1 <= len(history) <= parameters["episodes"]:
        raise ValueError("SAC parent selection history is incomplete")
    first = parameters["episodes"] - len(history) + 1
    updates = report.get("updates")
    # Before the first validation replay is below batch_size; safety stops may
    # shorten each episode to any length in 1..horizon.
    batch, horizon = parameters["batch_size"], parameters["horizon"]
    if type(updates) is not int or updates < 1:
        raise ValueError("invalid SAC parent update count")
    total = updates + batch - 1
    prefix_low = max(first - 1, batch - horizon, total - len(history) * horizon)
    prefix_high = min((first - 1) * horizon, batch - 1, total - len(history))
    if prefix_low > prefix_high or total < batch + len(history) - 1:
        raise ValueError("SAC parent warmup/update budget mismatch")
    for episode, item in enumerate(history, first):
        value = item.get("mean_return") if isinstance(item, dict) else None
        if (not isinstance(item, dict) or type(item.get("episode")) is not int or item["episode"] != episode
                or type(value) not in (float, int) or not math.isfinite(value)):
            raise ValueError("invalid SAC validation history")
    best = max(history, key=lambda item: item["mean_return"])["episode"]
    if type(report.get("best_episode")) is not int or report["best_episode"] != best:
        raise ValueError("SAC selection differs from first best validation episode")
    return best


def _inspect(root, order, observation, *, return_source):
    import torch

    from dsnnml.models.drl.sac import SACAgent, SACConfig
    from dsnnml.training.sac_offline import load_control_environment_bytes
    from dsnnml.training.sac_parent_weights import validate_selected_weights
    from dsnnml.training.sac_resume import recovery_context

    root = Path(root).absolute()
    if (root.name != observation["parent_job_id"] or order["order_id"] != observation["order_id"]
            or observation.get("file_status") != "verified"):
        raise ValueError("SAC numerical parent observation identity differs")
    node = order["recipe_snapshot"]["nodes"][0]
    spec = None
    if "incremental" in node["parameters"]:
        parameters, spec = candidate_parent_contract(order)
    else:
        parameters = sac_parameters(node["parameters"])
    definition = parameters.get("component_definition")
    artifact = ArtifactRef.from_value(order["data_bindings"][node["node_id"] + ".environment"])
    environment_path = artifact.local_path(verify_checksum=False)
    if environment_path is None:
        raise ValueError("SAC parent environment must be locally materialized")
    data = _read_file(environment_path, 16 * 1024 * 1024, missing_code="SAC_PARENT_ENVIRONMENT_MISSING")
    environment_hash = hashlib.sha256(data).hexdigest()
    if artifact.checksum != "sha256:" + environment_hash:
        raise ValueError("SAC parent environment checksum mismatch")
    environment = load_control_environment_bytes(data)
    states, actions = environment["A"].shape[0], environment["B"].shape[1]
    semantics = validate_control_semantics(artifact.metadata["control_semantics"], states, actions)
    if semantics["sha256"] != observation["control_semantics_sha256"]:
        raise ValueError("SAC parent environment dimensions/semantics differ")
    payloads, stage = {}, None
    remaining = 64 * 1024 * 1024
    for key in ("checkpoint", "selected_weights", "base_card"):
        path, size, manifest = _stage_snapshot_location(root, "SACAgent", key)
        if (manifest.get("execution_fingerprint") != observation["execution_fingerprint"]
                or stage is not None and stage != manifest):
            raise ValueError("SAC parent stage changed")
        stage = manifest
        content = _read_file(path, min(remaining, 32 * 1024 * 1024), missing_code="SAC_PARENT_ARTIFACT_MISSING")
        remaining -= len(content)
        digest = hashlib.sha256(content).hexdigest()
        if (len(content) != size or digest != observation["artifact_sha256"][key]
                or digest != manifest["artifact_integrity"][key]["sha256"]):
            raise ValueError("SAC parent artifact changed")
        payloads[key] = (json.loads(content) if key == "base_card" else
                         torch.load(io.BytesIO(content), map_location="cpu", weights_only=True))
    policy, selected, card = (payloads[k] for k in ("checkpoint", "selected_weights", "base_card"))
    policy_keys = {"schema", "state_dict", "report"}
    policy_schema = "sac-policy-v1"
    if definition is not None:
        policy_keys.update({"component_definition", "state_dim", "action_dim"})
        policy_schema = "sac-designed-policy-v1"
    if (not isinstance(policy, dict) or set(policy) != policy_keys or policy["schema"] != policy_schema):
        raise ValueError("SAC delivered policy identity mismatch")
    if definition is not None and (policy["component_definition"] != definition
            or type(policy["state_dim"]) is not int or policy["state_dim"] != states
            or type(policy["action_dim"]) is not int or policy["action_dim"] != actions):
        raise ValueError("SAC delivered policy architecture mismatch")
    report = policy["report"]
    if (not isinstance(report, dict) or report != card.get("training")
            or report.get("parameters") != parameters or report.get("component_definition") != definition
            or report.get("control_semantics") != semantics
            or any(stage["outputs"]["summary"].get(k) != v for k, v in report.items())):
        raise ValueError("SAC parent report differs across delivery artifacts")
    best = _selected_episode(report, parameters)
    context = recovery_context(environment, parameters, order["order_id"])
    if spec is not None:
        context["candidate"] = check_candidate_initialization(report.get("candidate_initialization"), spec)
    elif "candidate_initialization" in report:
        raise ValueError("ordinary SAC parent contains candidate initialization")
    # Read-only shape/content inspection runs with one worker thread; the saved
    # parent may have trained inline with more threads. Preserve that recorded
    # metadata, not the preview worker's setting. Execution compatibility is a
    # separate admission check, not proven by this numerical observation.
    parent_threads = selected.get("context", {}).get("torch_threads")
    if type(parent_threads) is not int or not 1 <= parent_threads <= 256:
        raise ValueError("invalid SAC parent thread metadata")
    context["torch_threads"] = parent_threads
    if spec is not None and spec["runtime"] != {
            key: context[key] for key in ("device", "torch_version", "numpy_version", "torch_threads")}:
        raise ValueError("SAC candidate runtime differs from admitted order")
    # Construction initializes random reference tensors; fork preserves caller RNG.
    with torch.random.fork_rng(devices=[]):
        agent = SACAgent(SACConfig(state_dim=states, action_dim=actions, hidden=parameters.get("hidden"), device="cpu",
            gamma=parameters["gamma"], tau=parameters["tau"], lr=parameters["lr"], component_definition=definition))
        validate_selected_weights(selected, agent, context, best, policy["state_dict"])
    if return_source:
        return {"weights": selected, "context": context, "policy_state": policy["state_dict"], "environment": environment}
    return {"parent_job_id": root.name, "numerical_status": "verified", "submission_status": "not_available",
            "parent_runtime": {key: context[key] for key in ("device", "torch_version", "numpy_version", "torch_threads")},
            "selected_episode": best, "parent_torch_threads": parent_threads, "environment_sha256": environment_hash,
            "selected_content_sha256": selected["content_sha256"], "control_semantics_sha256": semantics["sha256"]}


if __name__ == "__main__":
    import sys

    import onnx  # noqa: F401 -- Windows native import order
    import torch

    torch.set_num_threads(1)
    request = sys.stdin.buffer.read(8 * 1024 * 1024 + 1)
    if len(request) > 8 * 1024 * 1024:
        raise ValueError("SAC preview request exceeds byte budget")
    request = json.loads(request)
    result = inspect_sac_parent_numerical(request["root"], request["order"], request["observation"])
    if request.get("candidate_request") is not None:
        from dsnnml.service.sac_candidate_data import inspect_sac_candidate_data

        result["candidate"] = inspect_sac_candidate_data(request["order"],
            {**request["observation"], **result}, request["candidate_request"])
    Path(sys.argv[1]).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
