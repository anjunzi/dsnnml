"""Read-only ROM evidence validation against its pinned input; never reduce again."""

import hashlib
import json
import math
from pathlib import Path


def verify_fitted_state(context, result, report):
    import numpy as np
    import torch

    from dsnnml.training.evaluation_contract import regression_evaluation

    payload = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    if (type(payload) is not dict or payload.get("schema_version") != "1.0"
            or payload.get("component") != context.component or payload.get("node_id") != context.node_id
            or payload.get("execution_fingerprint") != context.execution_fingerprint
            or payload.get("parameters") != context.parameters
            or payload.get("fit_report") != report["fit_report"]
            or report.get("schema_version") != "1.0" or report.get("component") != context.component):
        raise ValueError("ROM checkpoint identity differs")
    ref = context.inputs["lti_system"]
    path = ref.local_path()
    if path is None or not path.is_file() or path.is_symlink():
        raise ValueError("ROM pinned input unavailable")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if ref.checksum != "sha256:" + digest.hexdigest():
        raise ValueError("ROM pinned input checksum differs")
    with np.load(path, allow_pickle=False) as source:
        full = {key: np.asarray(source[key], dtype=np.float64) for key in ("A", "B", "C", "D")}
    if any(v.ndim != 2 or not np.isfinite(v).all() for v in full.values()):
        raise ValueError("ROM original matrices invalid")
    a, b, c, d = (full[key] for key in ("A", "B", "C", "D"))
    n, m, p = a.shape[0], b.shape[1], c.shape[0]
    if (n < 2 or m < 1 or p < 1 or a.shape != (n, n) or b.shape != (n, m)
            or c.shape != (p, n) or d.shape != (p, m)
            or not np.allclose(d, 0, rtol=0, atol=1e-12)
            or not (np.linalg.eigvals(a).real < -1e-9).all()
            or report["input_shape"] != {k: list(v.shape) for k, v in full.items()}):
        raise ValueError("ROM original system contract differs")
    config, fit, state = payload["config"], payload["fit_report"], payload["state_dict"]
    r = config["n_states"]
    order = context.parameters["order"]
    krylov = context.component == "KrylovReducer"
    if (type(r) is not int or type(order) is not int or not 1 <= r <= order < n
            or set(config) != {"n_states", "n_inputs", "n_outputs"}
            or type(config["n_inputs"]) is not int or config["n_inputs"] != m
            or type(config["n_outputs"]) is not int or config["n_outputs"] != p
            or fit["full_order"] != n or fit["reduced_order"] != r
            or (krylov and m != 1) or (not krylov and r != order)
            or set(state) != {"A", "B", "C", "D"}):
        raise ValueError("ROM reduced dimensions differ")
    for key, shape in (("A", (r, r)), ("B", (r, m)), ("C", (p, r)), ("D", (p, m))):
        value = state[key]
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float64
                or tuple(value.shape) != shape or not torch.isfinite(value).all()):
            raise ValueError("ROM reduced tensor invalid")
    if not (torch.linalg.eigvals(state["A"]).real < -1e-9).all():
        raise ValueError("ROM reduced system unstable")
    projection = payload["projection"]
    kind = "orthogonal_arnoldi" if krylov else "balanced_petrov_galerkin"
    if (set(projection) != {"contract_id", "kind", "left", "right"}
            or projection["contract_id"] != "rom-projection-v1" or projection["kind"] != kind
            or report.get("projection") != {"contract_id": "rom-projection-v1", "kind": kind,
                                          "shape": [n, r], "checkpoint_key": "projection"}):
        raise ValueError("ROM projection contract differs or is missing")
    for key in ("left", "right"):
        value = projection[key]
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float64
                or tuple(value.shape) != (n, r) or not torch.isfinite(value).all()):
            raise ValueError("ROM projection tensor invalid")
    left, right = projection["left"], projection["right"]
    if (not torch.allclose(left.T @ right, torch.eye(r, dtype=torch.float64), atol=1e-8, rtol=1e-8)
            or (krylov and not torch.equal(left, right))):
        raise ValueError("ROM projection duality differs")
    expected = {"A": left.numpy().T @ a @ right.numpy(), "B": left.numpy().T @ b,
                "C": c @ right.numpy(), "D": d}
    with np.load(result.artifacts["matrices"], allow_pickle=False) as matrices:
        if set(matrices.files) != set(state):
            raise ValueError("ROM matrix archive members differ")
        for key, value in expected.items():
            if (matrices[key].dtype != np.float64 or not np.array_equal(matrices[key], state[key].numpy())
                    or not np.allclose(state[key].numpy(), value, rtol=1e-8, atol=1e-10)):
                raise ValueError("ROM state and source projection disagree")
    if krylov:
        if fit["expansion_point"] != float(context.parameters.get("expansion_point", 0.0)):
            raise ValueError("ROM expansion point differs")
    else:
        hsv = fit["hankel_singular_values"]
        if (type(hsv) is not list or len(hsv) != n
                or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in hsv)
                or any(a < b for a, b in zip(hsv, hsv[1:]))
                or not math.isclose(fit["hinf_error_bound"], 2 * sum(hsv[r:]), rel_tol=1e-8, abs_tol=1e-12)):
            raise ValueError("ROM Hankel report differs")
    grid = {"minimum_rad_s": float(context.parameters.get("frequency_min", 1e-3)),
            "maximum_rad_s": float(context.parameters.get("frequency_max", 1e3)),
            "points": int(context.parameters.get("frequency_points", 128))}
    metrics = result.metrics
    if (report["frequency_grid"] != grid or report["metrics"] != metrics
            or metrics["full_order"] != n or metrics["reduced_order"] != r or metrics["reduced_stable"] is not True
            or type(fit["h2_relative_error"]) not in (int, float) or fit["h2_relative_error"] < 0
            or metrics["h2_relative_error"] != fit["h2_relative_error"]
            or (not krylov and metrics["hinf_error_bound"] != fit["hinf_error_bound"])
            or any(result.outputs["summary"].get(key) != value for key, value in metrics.items())):
        raise ValueError("ROM report and stage metrics differ")
    card = json.loads(Path(result.artifacts["card"]).read_text("utf-8"))
    if (card.get("architecture") != context.component or card.get("extra", {}).get("fit_report") != fit
            or card.get("evaluation") != regression_evaluation({"summary": metrics, "per_variable": {}})
            or card.get("training") != {"mode": "offline_model_reduction", "full_order": n, "reduced_order": r}
            or card.get("input_variables") != (["u"] if m == 1 else [f"u_{i}" for i in range(m)])
            or card.get("output_variables") != (["y"] if p == 1 else [f"y_{i}" for i in range(p)])):
        raise ValueError("ROM fitted card differs")
    json.dumps([report, card, result.outputs, metrics], allow_nan=False)
