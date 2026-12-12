"""Read-only RBF delivery checks over authorized, digest-pinned local files.

Internal building block, not an API or recovery grant. Run in supervised CPU
isolation before admitting a complete stage. Never download, fit or write files.
"""

import hashlib
import io
import json
import math
import re
import zipfile

from dsnnml.service.pod_projection_execution import _read, _reference

DATA_BYTES = 64 * 1024 * 1024
CHECKPOINT_BYTES = 64 * 1024 * 1024
MODEL_BYTES = 64 * 1024 * 1024
JSON_BYTES = 2 * 1024 * 1024
ELEMENTS = 16_777_216
WORK = 64_000_000
ARRAYS = {"source_coords", "target_coords", "fit_samples", "validation_source_values", "validation_target_values"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("RBF JSON contains duplicate fields")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError("RBF JSON requires finite values")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def _same(actual, expected):
    """Structure/type exact; small relative tolerance only for numeric evidence."""
    if isinstance(expected, dict):
        valid = isinstance(actual, dict) and set(actual) == set(expected)
        if valid:
            for key in expected:
                _same(actual[key], expected[key])
    elif isinstance(expected, list):
        valid = isinstance(actual, list) and len(actual) == len(expected)
        if valid:
            for a, b in zip(actual, expected):
                _same(a, b)
    elif type(expected) is float:
        valid = (type(actual) in (int, float) and math.isfinite(actual)
                 and math.isclose(actual, expected, rel_tol=1e-6, abs_tol=0.))
    else:
        valid = type(actual) is type(expected) and actual == expected
    if not valid:
        raise ValueError("RBF evidence differs from fixed source, model or evaluation")


def load_inputs(source, *, parameters=None):
    """Bound compressed bytes, expanded bytes and NPY shape before allocation."""
    import numpy as np

    ref = _reference(source, "dataset", "npz")
    if ref.metadata.get("contract_id") != "rbf-interpolation-v1":
        raise ValueError("RBF source requires rbf-interpolation-v1")
    raw = _read(ref, DATA_BYTES)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = archive.infolist()
        if (len(infos) != len(ARRAYS) or {x.filename for x in infos} != {x + ".npy" for x in ARRAYS}
                or any(x.flag_bits & 1 or x.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) for x in infos)
                or sum(x.file_size for x in infos) > DATA_BYTES):
            raise ValueError("RBF NPZ members or expanded byte budget invalid")
        result, total = {}, 0
        for name in sorted(ARRAYS):
            with archive.open(name + ".npy") as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("RBF requires NPY 1/2")
                ranks = {2} if name.endswith("coords") else {2, 3}
                if (len(shape) not in ranks or any(type(n) is not int or n < 1 or n > ELEMENTS for n in shape)
                        or dtype != np.dtype("float32")):
                    raise ValueError("RBF array dimensions/dtype invalid")
                count = math.prod(shape)
                total += count
                if total > ELEMENTS or count * 4 > DATA_BYTES:
                    raise ValueError("RBF array element budget exceeded")
                data = stream.read(count * 4 + 1)
                if len(data) != count * 4:
                    raise ValueError("RBF NPY payload differs from its declared shape")
                array = np.frombuffer(data, dtype=dtype).reshape(shape, order="F" if fortran else "C").copy()
                if not np.isfinite(array).all():
                    raise ValueError("RBF source arrays must be finite")
                result[name] = array
    s, d = result["source_coords"].shape
    g, td = result["target_coords"].shape
    fit, vs, vt = (result[name] for name in ("fit_samples", "validation_source_values", "validation_target_values"))
    if (s < 2 or d not in {1, 2, 3} or td != d or fit.shape[0] < 2 or fit.shape[1] != s
            or vs.ndim != vt.ndim or vs.shape[0] != vt.shape[0] or vs.shape[1] != s or vt.shape[1] != g
            or vs.shape[2:] != vt.shape[2:]):
        raise ValueError("RBF source, fit and validation shapes disagree")
    channels = 1 if vs.ndim == 2 else vs.shape[2]
    candidates = 12 if (parameters or {}).get("c") is None else 0
    fit_rows = fit.shape[0] * (1 if fit.ndim == 2 else fit.shape[2])
    kernel_work = (candidates + 1) * s ** 3 + (candidates * fit_rows + g) * s ** 2
    if (kernel_work + vs.shape[0] * channels * s * g > WORK
            or total + s * s + g * s + vs.shape[0] * channels * g > ELEMENTS):
        raise ValueError("RBF validation evaluation budget exceeded")
    return ref, result


def _checkpoint(raw):
    import torch

    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = archive.infolist()
        if (not 1 <= len(infos) <= 32 or len({x.filename for x in infos}) != len(infos)
                or any(x.compress_type != zipfile.ZIP_STORED or x.flag_bits & 1 for x in infos)
                or sum(x.file_size for x in infos) > CHECKPOINT_BYTES
                or any(x.filename.endswith(".pkl") and x.file_size > JSON_BYTES for x in infos)):
            raise ValueError("RBF checkpoint archive exceeds supported bounds")
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def _onnx(raw, operator):
    import numpy as np
    import onnx

    model = onnx.load_model_from_string(raw)
    graph = model.graph
    if (len(graph.node) != 1 or len(graph.initializer) != 1 or len(graph.input) != 1 or len(graph.output) != 1
            or graph.sparse_initializer or model.functions or model.training_info
            or len(model.opset_import) != 1 or model.opset_import[0].domain or model.opset_import[0].version != 17):
        raise ValueError("RBF ONNX must contain the original single fixed matmul")
    weight, node = graph.initializer[0], graph.node[0]
    g, s = operator.shape
    if (node.op_type != "MatMul" or node.domain or node.attribute
            or list(node.input) != ["source_values", weight.name] or list(node.output) != ["dense_values"]
            or weight.name in {"source_values", "dense_values"} or not weight.name
            or weight.external_data or weight.data_location != onnx.TensorProto.DEFAULT
            or weight.data_type != onnx.TensorProto.FLOAT or list(weight.dims) != [s, g]):
        raise ValueError("RBF ONNX operator/weight identity invalid")
    for value, name, width in ((graph.input[0], "source_values", s), (graph.output[0], "dense_values", g)):
        tensor = value.type.tensor_type
        if (value.name != name or tensor.elem_type != onnx.TensorProto.FLOAT or len(tensor.shape.dim) != 2
                or tensor.shape.dim[0].dim_param != "batch" or tensor.shape.dim[1].dim_value != width):
            raise ValueError("RBF ONNX dynamic batch/width declaration invalid")
    if not np.array_equal(onnx.numpy_helper.to_array(weight), operator.numpy().T):
        raise ValueError("RBF ONNX weights differ from checkpoint")
    onnx.checker.check_model(model)


def inspect_artifacts(body):
    """Revalidate all bytes and semantics; caller must separately prove Run ownership."""
    import torch

    from dsnnml.models.reduction.rbf import RBFLifter, RBFLifterConfig
    from dsnnml.models.reduction.rbf_validation import verify_fit
    from dsnnml.training.evaluation_contract import regression_evaluation
    from dsnnml.training.metrics import compute_metrics

    if (not isinstance(body, dict) or set(body) != {"source", "artifacts", "parameters", "node_id", "execution_fingerprint", "run_id"}
            or any(not isinstance(body[k], str) or not body[k].strip() for k in ("node_id", "run_id"))
            or not isinstance(body["execution_fingerprint"], str)
            or re.fullmatch("[0-9a-f]{64}", body["execution_fingerprint"]) is None):
        raise ValueError("RBF check requires fixed node, execution and Run identities")
    parameters = body["parameters"]
    if not isinstance(parameters, dict) or set(parameters) - {"c", "ridge", "field_variables"}:
        raise ValueError("RBF first verification supports preset parameters only")
    source, arrays = load_inputs(body["source"], parameters=parameters)
    spec = {"checkpoint": ("checkpoint", "pt", CHECKPOINT_BYTES), "model": ("model", "onnx", MODEL_BYTES),
            "report": ("report", "json", JSON_BYTES), "base_card": ("report", "json", JSON_BYTES)}
    if not isinstance(body["artifacts"], dict) or set(body["artifacts"]) != set(spec):
        raise ValueError("RBF completed delivery requires all four artifacts")
    refs = {key: _reference(body["artifacts"][key], kind, fmt) for key, (kind, fmt, _) in spec.items()}
    raw = {key: _read(ref, spec[key][2]) for key, ref in refs.items()}
    checkpoint, report, card = _checkpoint(raw["checkpoint"]), _json(raw["report"]), _json(raw["base_card"])
    expected = {"schema_version": "1.0", "component": "RBFLifter", "node_id": body["node_id"],
                "execution_fingerprint": body["execution_fingerprint"], "parameters": parameters}
    if (not isinstance(checkpoint, dict) or set(checkpoint) != set(expected) | {"config", "state_dict", "fit_report"}
            or _canonical({key: checkpoint[key] for key in expected}) != _canonical(expected)):
        raise ValueError("RBF checkpoint execution identity differs")
    tensors = {key: torch.from_numpy(value) for key, value in arrays.items()}
    source_coords, target_coords, fit, vs, vt = (tensors[key] for key in (
        "source_coords", "target_coords", "fit_samples", "validation_source_values", "validation_target_values"))
    channels = 1 if vs.ndim == 2 else vs.shape[2]
    names = parameters.get("field_variables", [])
    if not isinstance(names, list) or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError("RBF field variable declarations invalid")
    names = [n.strip() for n in names] or [f"field_{i + 1}" for i in range(channels)]
    if len(names) != channels or len(set(names)) != channels:
        raise ValueError("RBF field variables differ from validation channels")
    config = {"source_dim": source_coords.shape[0], "target_dim": target_coords.shape[0],
              "coord_dim": source_coords.shape[1], "field_variables": names}
    _same(checkpoint["config"], config)
    model = RBFLifter(RBFLifterConfig(**config))
    # Validate serialized buffers before load_state_dict can cast or ignore types.
    state = checkpoint["state_dict"]
    if not isinstance(state, dict) or set(state) != set(model.state_dict()):
        raise ValueError("RBF checkpoint buffer names invalid")
    for key, value in state.items():
        if (type(value) is not torch.Tensor or value.dtype != torch.float32 or value.layout != torch.strided
                or value.device.type != "cpu" or value.shape != model.state_dict()[key].shape
                or not torch.isfinite(value).all()):
            raise ValueError("RBF checkpoint buffer shape/type/finite state invalid")
    model.load_state_dict(state, strict=True)
    model.c = checkpoint["fit_report"]["c"]
    flat_fit = fit if fit.ndim == 2 else fit.permute(0, 2, 1).reshape(-1, fit.shape[1])
    checked = verify_fit(model, checkpoint["fit_report"], source_coords, target_coords, flat_fit,
                         c=parameters.get("c"), ridge=parameters.get("ridge", 1e-6), field_variables=names)
    with torch.no_grad():
        prediction = model.lift(vs) if vs.ndim == 2 else model.lift_channels(vs)
    metrics = compute_metrics(prediction.reshape(-1, channels), vt.reshape(-1, channels), names)
    summary = {key: getattr(metrics, key) for key in ("r2", "rmse", "mae", "mape", "max_error")}
    summary.update(relative_l2=float(torch.linalg.norm(prediction - vt) / torch.linalg.norm(vt).clamp(min=1e-12)),
                   condition_number=checkpoint["fit_report"]["condition_number"],
                   loocv_error=checkpoint["fit_report"]["loocv_error"])
    _same(report, {"schema_version": "1.0", "component": "RBFLifter", "source_artifact": source.to_dict(),
        "source_file": source.local_path(verify_checksum=False).name, "parameters": parameters,
        "field_variables": names, "fit_report": checkpoint["fit_report"], "validation": {
            "samples": vs.shape[0], "channels": channels, "metrics": summary,
            "per_variable": metrics.per_variable, "metric_validity": metrics.metric_validity}})
    card_expected = {"schema_version": "1.0", "job_id": body["run_id"], "subject_id": body["run_id"],
        "subject_name": "RBFLifter standalone spatial reconstruction", "architecture": "RBFLifter", "num_params": 0,
        "input_variables": names, "output_variables": names, "normalization": {"applied": False},
        "training": {"mode": "offline_fit", "fit_samples": fit.shape[0]}, "physics": {"enabled": False},
        "evaluation": regression_evaluation({"summary": summary, "per_variable": metrics.per_variable,
                                              "metric_validity": metrics.metric_validity}),
        "artifacts": {name: str(refs[key].local_path(verify_checksum=False)) for name, key in (
            ("onnx_step_model", "model"), ("checkpoint", "checkpoint"), ("report", "report"))},
        "extra": {"delivery_type": "spatial_reconstruction_operator", "online_operation": "dense_values = source_values @ lift_operator.T",
                  "source_points": config["source_dim"], "target_points": config["target_dim"],
                  "coordinate_dimension": config["coord_dim"], "fit_report": checkpoint["fit_report"]}}
    if not isinstance(card, dict) or set(card) != set(card_expected) | {"generated_at", "framework"}:
        raise ValueError("RBF base card fields invalid")
    _same({key: card[key] for key in card_expected}, card_expected)
    _onnx(raw["model"], model.lift_operator)
    # Final byte observation; source mutation during numeric work is not cached.
    _read(source, DATA_BYTES)
    for key, ref in refs.items():
        _read(ref, spec[key][2])
    return {**checked, "contract": "rbf-artifact-check-v1", "evaluation_verified": True,
            "onnx_verified": True, "card_verified": True, "recovery_authorized": False,
            "request_sha256": hashlib.sha256(_canonical(body).encode()).hexdigest(),
            "source": source.to_dict(), "artifacts": {key: ref.to_dict() for key, ref in refs.items()}}


def verify_worker_report(body, report):
    """Parent binds its own worker evidence and rereads bytes; no tensor load."""
    source = _reference(body["source"], "dataset", "npz")
    specs = {"checkpoint": ("checkpoint", "pt", CHECKPOINT_BYTES), "model": ("model", "onnx", MODEL_BYTES),
             "report": ("report", "json", JSON_BYTES), "base_card": ("report", "json", JSON_BYTES)}
    if set(body["artifacts"]) != set(specs):
        raise ValueError("RBF worker source set invalid")
    refs = {key: _reference(body["artifacts"][key], kind, fmt) for key, (kind, fmt, _) in specs.items()}
    expected = {"contract": "rbf-artifact-check-v1", "fit_state_verified": True, "evaluation_verified": True,
        "onnx_verified": True, "card_verified": True, "training_performed": False, "recovery_authorized": False,
        "selection_verified": body["parameters"].get("c") is None, "operator_residual_verified": True,
        "request_sha256": hashlib.sha256(_canonical(body).encode()).hexdigest(),
        "source": source.to_dict(), "artifacts": {key: ref.to_dict() for key, ref in refs.items()}}
    if not isinstance(report, dict) or set(report) != set(expected) | {"work_units", "array_elements"}:
        raise ValueError("RBF worker evidence fields invalid")
    _same({key: report[key] for key in expected}, expected)
    for key, limit in (("work_units", WORK), ("array_elements", ELEMENTS)):
        if type(report[key]) is not int or not 0 < report[key] <= limit:
            raise ValueError("RBF worker budget evidence invalid")
    _read(source, DATA_BYTES)
    for key, ref in refs.items():
        _read(ref, specs[key][2])
    return report
