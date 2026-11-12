"""Fixed test-only SAC ONNX comparison, never training selection or approval."""

import hashlib

import numpy as np
import onnxruntime as ort

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.parent_snapshot import _stage_snapshot_location
from dsnnml.service.sac_parent_authority import inspect_sac_parent_files
from dsnnml.training.sac_offline import load_control_environment_bytes, transition


def compare_sac_models(parent_model, candidate_model, environments, horizon, *, check=lambda point: None):
    """Evaluate both deterministic actors on identical initial states and horizon."""
    if type(horizon) is not int or not 1 <= horizon <= 256 or set(environments) != {"parent_test", "candidate_test"}:
        raise ValueError("invalid SAC paired assessment budget or cohorts")
    sessions = []
    for model in (parent_model, candidate_model):
        if not isinstance(model, bytes) or not 0 < len(model) <= 32 * 1024 * 1024:
            raise ValueError("invalid SAC assessment model byte budget")
        check("sac_assessment_session")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        sessions.append(ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"]))
    cohorts = {}
    for name, environment in environments.items():
        initial = environment["test_initial_states"]
        if initial.ndim != 2 or not 1 <= len(initial) <= 256 or not np.isfinite(initial).all():
            raise ValueError("invalid SAC assessment test states")
        metrics = []
        for session in sessions:
            returns, stops = [], 0
            for row in initial:
                state, total = row.copy(), 0.
                for _ in range(horizon):
                    check("sac_paired_assessment_step")
                    output = session.run(["action"], {"state": state.reshape(1, -1)})[0]
                    if output.shape != (1, environment["B"].shape[1]):
                        raise ValueError("SAC assessment action shape differs")
                    state, reward, terminal = transition(environment, state, output[0])
                    total += reward
                    if terminal:
                        stops += 1
                        break
                returns.append(total)
            metrics.append(dict(mean_return=float(np.mean(returns)), safety_stops=stops, episodes=len(returns)))
        parent, candidate = metrics
        cohorts[name] = dict(parent=parent, candidate=candidate,
            delta_candidate_minus_parent=dict(mean_return=candidate["mean_return"] - parent["mean_return"],
                safety_stops=candidate["safety_stops"] - parent["safety_stops"]),
            initial_states_sha256=hashlib.sha256(np.asarray(initial, dtype="<f4").tobytes(order="C")).hexdigest())
    return dict(schema_version="1.0", contract="sac-fixed-test-pair-v1", horizon=horizon,
        cohorts=cohorts, evaluation_runtime="onnxruntime_cpu", test_used_for_selection=False,
        production_approved=False, decision="not_evaluated",
        metric_directions=dict(mean_return="higher_is_better", safety_stops="lower_is_better"),
        reward="-sum(state**2)-0.05*sum(action**2)", state_safety_abs_limit=10,
        parent_model_sha256=hashlib.sha256(parent_model).hexdigest(),
        candidate_model_sha256=hashlib.sha256(candidate_model).hexdigest())


def assess_sac_candidate(repository, jobs_root, order, environment, candidate_model, *, check):
    """Revalidate authority, stage-owned ONNX and pinned parent environment."""
    node = order["recipe_snapshot"]["nodes"][0]
    spec = node["parameters"]["incremental"]
    parent_id = spec["parent_job_id"]
    before = inspect_sac_parent_files(repository, jobs_root, parent_id)
    if before["artifact_sha256"]["model"] != spec["observed_hashes"]["model"]:
        raise ValueError("SAC assessment parent model identity changed")
    parent = repository.get_run_with_order(parent_id)
    parent_node = parent["order"]["recipe_snapshot"]["nodes"][0]
    ref = ArtifactRef.from_value(parent["order"]["data_bindings"][parent_node["node_id"] + ".environment"])
    content = _read_file(ref.local_path(verify_checksum=False), 16 * 1024 * 1024, missing_code="SAC_ASSESSMENT_DATA_MISSING")
    digest = hashlib.sha256(content).hexdigest()
    if ref.checksum != "sha256:" + digest or digest != spec["observed_hashes"]["environment"]:
        raise ValueError("SAC assessment parent environment changed")
    parent_environment = load_control_environment_bytes(content)
    if any(not np.array_equal(parent_environment[key], environment[key]) for key in ("A", "B")):
        raise ValueError("SAC assessment requires frozen dynamics")
    path, size, _ = _stage_snapshot_location(jobs_root / parent_id, "SACAgent", "model")
    model = _read_file(path, 32 * 1024 * 1024, missing_code="SAC_ASSESSMENT_MODEL_MISSING")
    if len(model) != size or hashlib.sha256(model).hexdigest() != spec["observed_hashes"]["model"]:
        raise ValueError("SAC assessment parent ONNX changed")
    check("sac_assessment_start")
    result = compare_sac_models(model, candidate_model,
        dict(parent_test=parent_environment, candidate_test=environment), node["parameters"]["horizon"], check=check)
    check("sac_assessment_complete")
    if inspect_sac_parent_files(repository, jobs_root, parent_id) != before:
        raise ValueError("SAC parent changed during assessment")
    result.update(parent_job_id=parent_id, parent_order_id=spec["parent_order_id"],
        parent_environment_sha256=digest, candidate_environment_sha256=spec["observed_hashes"]["candidate_environment"],
        control_semantics_sha256=spec["observed_hashes"]["control_semantics"])
    return result
