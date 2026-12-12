"""Read-only DMD completed-state identity; never refit or recompute an SVD."""

import json
import math
from pathlib import Path


def verify_fitted_state(context, result, report):
    import torch

    payload = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or payload.get("schema_version") != "1.0"
            or payload.get("component") != "DMDReducer" or payload.get("node_id") != context.node_id
            or payload.get("execution_fingerprint") != context.execution_fingerprint
            or payload.get("parameters") != context.parameters
            or payload.get("columns") != report["columns"] or payload.get("fit_report") != report["fit_report"]):
        raise ValueError("DMD fitted checkpoint identity differs")
    config, state, fit, split = payload["config"], payload["state_dict"], report["fit_report"], report["split"]
    columns = report["columns"]
    d, r = config["field_dim"], config["n_modes"]
    from dsnnml.domain.reduction_geometry import snapshot_training_rows

    if (type(columns) is not list or not columns or any(type(c) is not str or not c for c in columns)
            or len(set(columns)) != len(columns) or set(config) != {"field_dim", "n_modes", "dt", "field_variables"}
            or type(d) is not int or type(r) is not int or d != len(columns) or not 1 <= r <= d
            or config["field_variables"] != columns or fit["field_dim"] != d or fit["n_modes"] != r
            or any(type(split.get(key)) is not int for key in ("total_snapshots", "train_snapshots", "holdout_snapshots"))
            or split["total_snapshots"] < 4
            or split["train_snapshots"] != snapshot_training_rows(split["total_snapshots"], "DMDReducer")
            or split["holdout_snapshots"] != split["total_snapshots"] - split["train_snapshots"]
            or fit["n_snapshots"] != split["train_snapshots"] or r > fit["n_snapshots"] - 1
            or context.parameters.get("n_modes") not in (None, r)
            or set(state) != {"modes", "eigenvalues", "omega", "amplitudes", "dt"}):
        raise ValueError("DMD fitted dimensions or partition differ")
    for name, shape in (("modes", (d, r)), ("eigenvalues", (r,)), ("omega", (r,)), ("amplitudes", (r,)), ("dt", ())):
        tensor = state[name]
        dtype = torch.float32 if name == "dt" else torch.complex64
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype or tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
            raise ValueError("DMD fitted tensor invalid")
    dt = config["dt"]
    if (type(dt) not in (float, int) or not math.isfinite(dt) or dt <= 0
            or dt != float(context.parameters.get("dt", 1.0))
            or not math.isclose(float(state["dt"]), dt, rel_tol=1e-6, abs_tol=0)
            or (state["eigenvalues"].abs() == 0).any()
            or not torch.allclose(state["omega"], torch.log(state["eigenvalues"]) / dt, rtol=1e-5, atol=1e-5)):
        raise ValueError("DMD timestep or discrete/continuous dynamics differ")
    for name, expected in (("frequencies", state["omega"].imag / (2 * torch.pi)), ("growth_rates", state["omega"].real)):
        values = fit[name]
        if (type(values) is not list or len(values) != r
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in values)
                or not torch.allclose(torch.tensor(values, dtype=torch.float32), expected, rtol=1e-5, atol=1e-5)):
            raise ValueError("DMD fitted frequency or growth report differs")
    if (type(fit["energy_captured"]) not in (float, int) or not 0 <= fit["energy_captured"] <= 1.0001
            or type(fit["reconstruction_mape"]) not in (float, int) or fit["reconstruction_mape"] < 0):
        raise ValueError("DMD fitted energy or reconstruction report invalid")
    card = json.loads(Path(result.artifacts["card"]).read_text("utf-8"))
    if (card.get("architecture") != "DMDReducer" or card.get("training", {}).get("mode") != "offline_fit"
            or card.get("extra", {}).get("fit_report") != fit
            or any(card["training"].get(k) != split[k] or result.outputs["summary"].get(k) != split[k]
                   for k in ("train_snapshots", "holdout_snapshots"))):
        raise ValueError("DMD fitted card differs")
    json.dumps([report, card, result.outputs, result.metrics], allow_nan=False)
