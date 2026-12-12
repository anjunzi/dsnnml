"""Original field inference description, separate from model cards/checkpoints.

Creation belongs to the original executor. A digest returned with its result is
the owner's reference, not a signature or permission to publish historical Runs.
No training, source download or publication recovery is performed here.
"""

import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path

from dsnnml.service.s3_publication_intent import _observe

MAX_METADATA_BYTES = 32 * 1024 * 1024
MAX_MODEL_BYTES = 256 * 1024 * 1024
FILENAME = "inference_metadata.json"


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value):
    return "sha256:" + hashlib.sha256(_canonical(value)).hexdigest()


def _name(value):
    if type(value) is not str or not value.strip() or len(value) > 128 or any(ord(c) < 32 for c in value):
        raise ValueError("field inference metadata requires bounded nonempty labels")
    return value


def _optional_names(value, size):
    if value is None:
        return None
    if type(value) is not list or len(value) != size:
        raise ValueError("field inference variable names differ from actual array columns")
    result = [_name(v) for v in value]
    if len(set(result)) != len(result):
        raise ValueError("field inference variable names must be unique")
    return result


def _variables(metadata, n_inputs, n_outputs):
    inputs = ["condition_" + str(i) for i in range(n_inputs)]
    outputs = ["field_" + str(i) for i in range(n_outputs)]
    physical_inputs = _optional_names(metadata.get("condition_variables"), n_inputs)
    physical_outputs = _optional_names(metadata.get("field_variables"), n_outputs)
    units = metadata.get("variable_units", {})
    if type(units) is not dict:
        raise ValueError("field inference variable units require an explicit mapping")
    for name, unit in units.items():
        _name(name)
        _name(unit)
    # Physical names and units are data-owner assertions, not renamed model I/O.
    return dict(inputs=inputs, outputs=outputs, physical_inputs=physical_inputs,
                physical_outputs=physical_outputs, names_source="executor_placeholders",
                physical_semantics_source="dataset_owner_if_provided",
                input_units=[units.get(n) for n in (physical_inputs or inputs)],
                output_units=[units.get(n) for n in (physical_outputs or outputs)])


def _signature(n_inputs, n_nodes, n_vars, hidden_dims):
    inputs = [dict(name="x_t", dtype="float32", shape=[1, n_inputs])]
    outputs = [dict(name="field_t", dtype="float32", shape=[1, n_nodes * n_vars])]
    for index, width in enumerate(hidden_dims):
        for prefix in ("h", "c"):
            name = prefix + "_" + str(index)
            inputs.append(dict(name=name, dtype="float32", shape=[1, 1, width]))
            outputs.append(dict(name=name + "_new", dtype="float32", shape=[1, 1, width]))
    return dict(batch_size=1, inputs=inputs, outputs=outputs, initial_state="zeros",
                state_batch_axis=1, field_batch_axis=0, state_feedback="same_name_without_new_suffix",
                normalization="embedded", pod_basis="embedded", spatial_lift="embedded")


def _read_pinned(root, receipt, limit):
    """Read bounded original bytes, comparing to an independent owner receipt."""
    if (type(receipt) is not dict or set(receipt) != {"path", "size_bytes", "checksum"}
            or type(receipt["size_bytes"]) is not int
            or _observe(root, receipt["path"], limit) != receipt):
        raise ValueError("field inference metadata receipt differs from original bytes")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(str(root / receipt["path"]), flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("field inference metadata requires a regular file")
        payload = stream.read(limit + 1)
    if (len(payload) != receipt["size_bytes"] or len(payload) > limit
            or "sha256:" + hashlib.sha256(payload).hexdigest() != receipt["checksum"]
            or _observe(root, receipt["path"], limit) != receipt):
        raise ValueError("field inference metadata changed during reading")
    return payload


def validate_fixed_metadata(*, root, model_path, order, source_run_id, receipt):
    """Recheck the original receipt without loading data or changing any file.

    The caller supplies the authoritative executor/intent receipt. A digest
    supplied alongside an arbitrary replacement file is not ownership proof.
    """
    root = Path(root)
    if type(receipt) is not dict or receipt.get("path") != FILENAME:
        raise ValueError("field inference metadata requires its original role receipt")
    payload = _read_pinned(root, receipt, MAX_METADATA_BYTES)
    value = json.loads(payload)
    if (type(value) is not dict or _canonical(value) != payload
            or value.get("schema_version") != "field-inference-metadata-v1"
            or value.get("component") != "FieldSurrogate"
            or value.get("source_run_id") != source_run_id
            or value.get("order_id") != order.get("order_id")
            or value.get("order_checksum") != _digest(order)):
        raise ValueError("field inference metadata original identity is invalid")
    relative = Path(model_path).absolute().relative_to(root).as_posix()
    model = _observe(root, relative, MAX_MODEL_BYTES)
    if value.get("model") != {key: model[key] for key in ("size_bytes", "checksum")}:
        raise ValueError("field inference metadata model identity differs")
    model_bytes = _read_pinned(root, model, MAX_MODEL_BYTES)
    try:
        _check_description(value, order, model_bytes)
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("field inference metadata description is invalid") from exc
    return value


def _onnx_signature(payload, *, dynamic_batch=False):
    import onnx

    model = onnx.load_model_from_string(payload)
    # Never resolve an external tensor path, including tensors inside attributes,
    # functions and nested graphs. Walk protobuf messages with explicit bounds.
    stack, visited = [(model, 0)], 0
    while stack:
        message, depth = stack.pop()
        visited += 1
        if depth > 64 or visited > 100000:
            raise ValueError("field inference model exceeds structural limits")
        if isinstance(message, onnx.TensorProto) and (message.external_data or message.data_location == onnx.TensorProto.EXTERNAL):
            raise ValueError("field inference model must embed all tensors")
        for descriptor, child in message.ListFields():
            if descriptor.type == descriptor.TYPE_MESSAGE:
                children = child if descriptor.label == descriptor.LABEL_REPEATED else [child]
                stack.extend((item, depth + 1) for item in children)
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as exc:
        raise ValueError("field inference model is not a valid ONNX graph") from exc

    def describe(items):
        result = []
        for item in items:
            tensor = item.type.tensor_type
            dims = tensor.shape.dim
            if not item.type.HasField("tensor_type") or tensor.elem_type != onnx.TensorProto.FLOAT or not dims:
                raise ValueError("field inference requires float32 ONNX dimensions")
            shape = []
            for index, dim in enumerate(dims):
                if dynamic_batch and index == 0 and dim.HasField("dim_param") and dim.dim_param == "batch":
                    shape.append("batch")
                elif dim.HasField("dim_value") and dim.dim_value > 0:
                    shape.append(dim.dim_value)
                else:
                    raise ValueError("field inference has unsupported ONNX dimensions")
            result.append(dict(name=item.name, dtype="float32", shape=shape))
        return result

    return describe(model.graph.input), describe(model.graph.output)


def _check_description(value, order, model_bytes):
    if set(value) != {"schema_version", "component", "source_run_id", "order_id", "order_checksum",
                      "model", "source_data", "geometry", "variables", "inference"}:
        raise ValueError("field inference metadata has unsupported fields")
    source = value["source_data"]
    candidates = [binding for key, binding in order["data_bindings"].items()
                  if key.endswith(".training_data") and isinstance(binding, dict)
                  and all(binding.get(k) == source.get(k) for k in ("artifact_id", "version", "checksum"))]
    if len(candidates) != 1:
        raise ValueError("field inference metadata requires the exact original source")
    owner_metadata = candidates[0].get("metadata", {})
    if (set(source) != {"artifact_id", "version", "checksum", "contract_id"}
            or source["contract_id"] != owner_metadata.get("contract_id")):
        raise ValueError("field inference metadata source contract differs")
    geometry = value["geometry"]
    if set(geometry) != {"layout", "node_count", "coordinate_dim", "coordinates", "coordinate_system",
                         "coordinate_unit", "coordinates_checksum"}:
        raise ValueError("field inference metadata geometry fields differ")
    coordinates, count, dim = geometry["coordinates"], geometry["node_count"], geometry["coordinate_dim"]
    if (geometry["layout"] != "point_major_variable_minor" or type(count) is not int or count < 1
            or type(dim) is not int or dim not in (2, 3) or type(coordinates) is not list
            or len(coordinates) != count or any(type(row) is not list or len(row) != dim for row in coordinates)
            or any(type(v) not in (int, float) or not math.isfinite(v) for row in coordinates for v in row)
            or geometry["coordinates_checksum"] != _digest(coordinates)):
        raise ValueError("field inference metadata coordinates are invalid")
    for key in ("coordinate_system", "coordinate_unit"):
        if geometry[key] != owner_metadata.get(key):
            raise ValueError("field inference metadata physical coordinate semantics differ")
        if geometry[key] is not None:
            _name(geometry[key])
    inputs, outputs = _onnx_signature(model_bytes)
    if (not inputs or len(inputs) < 3 or len(inputs) % 2 != 1 or len(outputs) != len(inputs)
            or len(inputs[0]["shape"]) != 2 or len(outputs[0]["shape"]) != 2
            or outputs[0]["shape"][1] % count):
        raise ValueError("field inference model layout is inconsistent")
    n_inputs, n_vars = inputs[0]["shape"][1], outputs[0]["shape"][1] // count
    hidden = [item["shape"][-1] for item in inputs[1::2]]
    if len(hidden) > 32 or any(not 1 <= width <= 4096 for width in hidden):
        raise ValueError("field inference hidden dimensions exceed limits")
    expected = _signature(n_inputs, count, n_vars, hidden)
    if (inputs != expected["inputs"] or outputs != expected["outputs"]
            or _canonical(value["inference"]) != _canonical(expected)
            or _canonical(value["variables"]) != _canonical(_variables(owner_metadata, n_inputs, n_vars))):
        raise ValueError("field inference metadata differs from original semantics or actual ONNX signature")


def write_fixed_metadata(context, *, model_path, dense_coords, n_inputs, n_vars, hidden_dims):
    """Write once from the original execution's arrays and immutable source ref.

    Legacy standalone node calls without an owning order keep their old output.
    Existing files are never overwritten, even if they appear incomplete.
    """
    runtime = context.runtime
    order = runtime.metadata.get("production_order")
    if order is None:
        return None
    if type(order) is not dict or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", order.get("order_id", "")):
        raise ValueError("field inference metadata requires the original order identity")
    root = runtime.local_workspace()
    source = context.inputs["training_data"]
    original = order.get("data_bindings", {}).get(context.node_id + ".training_data", {})
    version = original.get("version")
    if not isinstance(version, str) or not version.strip() or not original.get("checksum"):
        return None  # Local production without pinned identity creates no remote evidence.
    source_identity = {key: getattr(source, key) for key in ("artifact_id", "version", "checksum")}
    if any(original.get(key) != value for key, value in source_identity.items()):
        raise ValueError("field inference source differs from the original order")
    from dsnnml.domain.field_geometry import MAX_FIELD_BYTES

    path = source.local_path()
    observed = _observe(path.parent, path.name, MAX_FIELD_BYTES)
    if observed["checksum"] != source.checksum:
        raise ValueError("field inference source changed during execution")
    if (type(n_inputs) is not int or n_inputs < 1 or type(n_vars) is not int or n_vars < 1
            or not isinstance(hidden_dims, list) or not hidden_dims
            or any(type(n) is not int or not 1 <= n <= 4096 for n in hidden_dims)
            or len(hidden_dims) > 32):
        raise ValueError("field inference dimensions are invalid")
    if len(dense_coords.shape) != 2 or dense_coords.shape[0] < 1 or dense_coords.shape[1] not in (2, 3):
        raise ValueError("field inference requires ordered 2D/3D target coordinates")
    coordinates = dense_coords.tolist()
    metadata = source.metadata
    geometry = dict(layout="point_major_variable_minor", node_count=len(coordinates),
                    coordinate_dim=int(dense_coords.shape[1]), coordinates=coordinates,
                    coordinate_system=metadata.get("coordinate_system"),
                    coordinate_unit=metadata.get("coordinate_unit"))
    for key in ("coordinate_system", "coordinate_unit"):
        if geometry[key] is not None:
            _name(geometry[key])
    geometry["coordinates_checksum"] = _digest(coordinates)
    relative = Path(model_path).absolute().relative_to(root).as_posix()
    model = _observe(root, relative, MAX_MODEL_BYTES)
    value = dict(schema_version="field-inference-metadata-v1", component="FieldSurrogate",
                 source_run_id=runtime.run_id, order_id=order["order_id"], order_checksum=_digest(order),
                 model={key: model[key] for key in ("size_bytes", "checksum")},
                 source_data=dict(source_identity, contract_id=metadata.get("contract_id")),
                 geometry=geometry, variables=_variables(metadata, n_inputs, n_vars),
                 inference=_signature(n_inputs, len(coordinates), n_vars, hidden_dims))
    payload = _canonical(value)
    if len(payload) > MAX_METADATA_BYTES:
        raise ValueError("field inference metadata exceeds bounded delivery size")
    # Validate against the original order and actual export before producing the
    # new sidecar. A runtime copy of metadata cannot invent physical semantics.
    _check_description(value, order, _read_pinned(root, model, MAX_MODEL_BYTES))
    destination = root / FILENAME
    # A crash may retain a partial file, but cannot return its receipt or grant
    # publication. Never replace it or invent a completion receipt on retry.
    with destination.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return _observe(root, FILENAME, MAX_METADATA_BYTES)
