"""Original preset temporal export facts and read-only, receipt-bound validation.

ONNX annotations describe the original fit, not authority to publish. Callers
must retain the executing decoder's independent receipt; no old Run is repaired.
"""

import json
import math
import os
import re
import stat
from pathlib import Path

from dsnnml.service.field_inference_metadata import (
    FILENAME,
    MAX_METADATA_BYTES,
    MAX_MODEL_BYTES,
    _canonical,
    _digest,
    _name,
    _onnx_signature,
    _optional_names,
    _read_pinned,
)
from dsnnml.service.s3_publication_intent import _observe

FACTS_KEY = "dsnnml.temporal.original_fit.v1"


def _eligible(context):
    order = context.runtime.metadata.get("production_order")
    if order is None:
        return None
    graph = order["recipe_snapshot"]
    nodes = graph["nodes"]
    if (str(context.runtime.device) != "cpu" or order.get("initialization_policy") != "fresh"
            or order.get("requested_delivery_format") != "onnx" or graph.get("training_mode") != "staged"
            or len(nodes) != 3 or {n["component"] for n in nodes} != {"PODReducer", "LSTMBlackbox", "PODDecoder"}
            or any(n.get("parameters", {}).get(k) is not None
                   for n in nodes for k in ("component_definition", "incremental"))):
        return None
    pod = next(n for n in nodes if n["component"] == "PODReducer")
    ref = order["data_bindings"][pod["node_id"] + ".snapshots"]
    if not ref.get("version"):
        return None  # Local unversioned orders retain their existing behavior.
    return order


def stamp_temporal_export(context, *, model_path, data, fit):
    """Annotate only this executing original temporary export, before validation."""
    order = _eligible(context)
    if order is None:
        return False
    import onnx

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.domain.temporal_geometry import MAX_TEMPORAL_BYTES
    from dsnnml.training.temporal_field_training import basis_identity, temporal_source_identity

    parameters = order["recipe_snapshot"]["metadata"]["temporal_data"]
    if (list(data.point_ids) != parameters["point_ids"]
            or list(data.field_variables) != parameters["field_variables"]
            or fit.point_ids != data.point_ids or fit.field_variables != data.field_variables
            or fit.model.sequence_length != parameters["sequence_length"]
            or fit.source_identity != temporal_source_identity(data)
            or fit.basis_identity != basis_identity(fit.model.pod, field_variables=data.field_variables,
                                                    point_ids=data.point_ids)
            or not math.isclose(fit.time_step, float(data.times[1] - data.times[0]), rel_tol=1e-6)):
        raise ValueError("temporal metadata differs from executing fit/data")
    pod = next(n for n in order["recipe_snapshot"]["nodes"] if n["component"] == "PODReducer")
    original = order["data_bindings"][pod["node_id"] + ".snapshots"]
    source = ArtifactRef.from_value(context.runtime.metadata["source_artifact"])
    if any(original[k] != getattr(source, k) for k in ("artifact_id", "version", "checksum")):
        raise ValueError("temporal metadata source differs from original order")
    path = source.local_path()
    if _observe(path.parent, path.name, MAX_TEMPORAL_BYTES)["checksum"] != source.checksum:
        raise ValueError("temporal metadata source changed during execution")
    facts = dict(order_checksum=_digest(order), source_run_id=context.runtime.run_id,
                 sampling_interval=fit.time_step, basis_identity=fit.basis_identity,
                 source_identity=fit.source_identity, n_modes=fit.model.pod.config.n_modes)
    path = Path(model_path)
    # The executor's private temporary filename starts with a dot and is not a
    # public artifact path. Do not weaken _observe's public path restrictions.
    if path.is_symlink():
        raise ValueError("temporal export must be a regular private file")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(str(path), flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("temporal export must be a regular private file")
        payload = stream.read(MAX_MODEL_BYTES + 1)
    if len(payload) > MAX_MODEL_BYTES:
        raise ValueError("temporal export exceeds bounded delivery size")
    _onnx_signature(payload, dynamic_batch=True)  # Reject external tensors before loading.
    model = onnx.load_model_from_string(payload)
    if any(p.key == FACTS_KEY for p in model.metadata_props):
        raise ValueError("temporal original export facts already exist")
    entry = model.metadata_props.add()
    entry.key, entry.value = FACTS_KEY, _canonical(facts).decode("utf-8")
    path.write_bytes(model.SerializeToString())
    return True


def _description(order, payload, source_run_id):
    import onnx

    parameters = order["recipe_snapshot"]["metadata"]["temporal_data"]
    points = _optional_names(parameters["point_ids"], len(parameters["point_ids"]))
    variables = _optional_names(parameters["field_variables"], len(parameters["field_variables"]))
    sequence, stride = parameters["sequence_length"], parameters.get("stride", 1)
    if not points or not variables or any(type(n) is not int or n < 1 for n in (sequence, stride)):
        raise ValueError("temporal metadata requires positive axes and window")
    pod = next(n for n in order["recipe_snapshot"]["nodes"] if n["component"] == "PODReducer")
    key = pod["node_id"] + ".snapshots"
    ref = order["data_bindings"][key]
    identity = {k: ref[k] for k in ("artifact_id", "version", "checksum")}
    _name(identity["artifact_id"])
    _name(identity["version"])
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", identity["checksum"]):
        raise ValueError("temporal metadata requires original source digest")
    units = ref.get("metadata", {}).get("variable_units", {})
    if type(units) is not dict:
        raise ValueError("temporal metadata units require an explicit mapping")
    for name, unit in units.items():
        _name(name)
        _name(unit)
    time_unit = ref.get("metadata", {}).get("time_unit")
    if time_unit is not None:
        _name(time_unit)
    width = len(points) * len(variables)
    inference = dict(inputs=[dict(name="history", dtype="float32", shape=["batch", sequence * width])],
                     outputs=[dict(name="next_field", dtype="float32", shape=["batch", width])],
                     state="none", batch_axis=0, flatten_order="time_point_variable_C",
                     output_order="point_variable_C", pod_encode_decode="embedded",
                     coefficient_normalization="embedded", spatial_lift="none")
    if _onnx_signature(payload, dynamic_batch=True) != (inference["inputs"], inference["outputs"]):
        raise ValueError("temporal metadata differs from ONNX signature")
    entries = [p.value for p in onnx.load_model_from_string(payload).metadata_props if p.key == FACTS_KEY]
    if len(entries) != 1:
        raise ValueError("temporal metadata requires unique original export facts")
    facts = json.loads(entries[0])
    if (type(facts) is not dict or set(facts) != {"order_checksum", "source_run_id", "sampling_interval",
                                                "basis_identity", "source_identity", "n_modes"}
            or _canonical(facts).decode("utf-8") != entries[0]
            or facts["order_checksum"] != _digest(order) or facts["source_run_id"] != source_run_id
            or type(facts["sampling_interval"]) not in (int, float)
            or not math.isfinite(facts["sampling_interval"]) or facts["sampling_interval"] <= 0
            or type(facts["n_modes"]) is not int or not 1 <= facts["n_modes"] <= width
            or any(not isinstance(facts[k], str) or not re.fullmatch(r"[0-9a-f]{64}", facts[k])
                   for k in ("basis_identity", "source_identity"))):
        raise ValueError("temporal metadata original export facts are invalid")
    return dict(source_data={key: identity},
                geometry=dict(kind="fixed_ordered_points", point_ids=points, physical_coordinates=None,
                              coordinate_unit=None, coordinate_system=None),
                variables=dict(names=variables, units=[units.get(n) for n in variables], names_source="recipe"),
                temporal=dict(sequence_length=sequence, sampling_interval=facts["sampling_interval"],
                              time_unit=time_unit, prediction_horizon_steps=1, training_window_stride=stride,
                              mode="observed_history_one_step"),
                projection={k: facts[k] for k in ("basis_identity", "source_identity", "n_modes")}, inference=inference)


def _value(root, model_path, order, source_run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", order.get("order_id", "")):
        raise ValueError("temporal metadata requires original order identity")
    relative = Path(model_path).absolute().relative_to(root).as_posix()
    receipt = _observe(root, relative, MAX_MODEL_BYTES)
    description = _description(order, _read_pinned(root, receipt, MAX_MODEL_BYTES), source_run_id)
    return dict(schema_version="temporal-field-inference-metadata-v1", execution_shape="same_grid_temporal_v1",
                source_run_id=source_run_id, order_id=order["order_id"], order_checksum=_digest(order),
                model={k: receipt[k] for k in ("size_bytes", "checksum")}, **description)


def write_temporal_metadata(context, *, model_path):
    """Create once; unsupported and legacy node contexts produce no new receipt."""
    order = _eligible(context)
    if order is None:
        return None
    root = context.runtime.local_workspace()
    payload = _canonical(_value(root, model_path, order, context.runtime.run_id))
    if len(payload) > MAX_METADATA_BYTES:
        raise ValueError("temporal metadata exceeds bounded delivery size")
    with (root / FILENAME).open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return _observe(root, FILENAME, MAX_METADATA_BYTES)


def validate_temporal_metadata(*, root, model_path, order, source_run_id, receipt):
    """Check original metadata/model with no data loading, training or writes."""
    root = Path(root)
    if type(receipt) is not dict or receipt.get("path") != FILENAME:
        raise ValueError("temporal metadata requires the original owner receipt")
    payload = _read_pinned(root, receipt, MAX_METADATA_BYTES)
    try:
        value = json.loads(payload)
        if _canonical(value) != payload or payload != _canonical(_value(root, model_path, order, source_run_id)):
            raise ValueError("temporal metadata differs from original order/model")
    except (KeyError, TypeError, IndexError, OverflowError, StopIteration) as exc:
        raise ValueError("temporal metadata description is invalid") from exc
    return value
