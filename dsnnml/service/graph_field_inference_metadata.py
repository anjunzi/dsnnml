"""Original fixed POD/GNN/decoder inference contract, not physical geometry.

Only the executing decoder creates this description. Read-only verification
requires its independent owner receipt; it never trains or repairs old Runs.
"""

import hashlib
import json
import os
import re
from pathlib import Path

from dsnnml.domain.gnn_architecture import gnn_defaults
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

SAVED_GNN_FACTS_KEY = "dsnnml.graph_field.original_saved_gnn.v1"
DERIVED_POD_FACTS_KEY = "dsnnml.graph_field.original_derived_pod.v1"


def _saved_definition(order, *, derived=False):
    from dsnnml.domain.gnn_architecture import validate_gnn_definition
    from dsnnml.domain.gnn_incremental import field_candidate_nodes
    from dsnnml.domain.model_graph import ModelGraph

    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    pod, network, decoder = field_candidate_nodes(graph)
    if (decoder.parameters or ("component_definition" in pod.parameters and not derived)
            or any("incremental" in n.parameters for n in graph.nodes)
            or order.get("initialization_policy") != "fresh"
            or order.get("requested_delivery_format") != "onnx" or order.get("training_control")):
        raise ValueError("saved GNN description requires fixed fresh field delivery")
    return validate_gnn_definition(network.parameters["component_definition"])


def _derived_definition(order):
    from dsnnml.domain.pod_identity import resolve_field_pod_parameters

    parameters = _nodes(order)["PODReducer"].get("parameters", {})
    return resolve_field_pod_parameters(parameters)["component_definition"]


def _check_derived_configuration(definition, configuration, pod, variables):
    expected = dict(field_dim=pod["field_dim"], n_modes=pod["n_modes"], field_variables=variables)
    requested = definition["configuration"]["n_modes"]
    if (_canonical(configuration) != _canonical(expected)
            or (requested is not None and requested != pod["n_modes"])):
        raise ValueError("derived POD configuration differs from original fitted dimensions")


def _tensor_description(tensor):
    import numpy as np
    import onnx

    if tensor.data_type != onnx.TensorProto.FLOAT:
        raise ValueError("original POD constants require float32")
    values = onnx.numpy_helper.to_array(tensor)
    if not np.isfinite(values).all():
        raise ValueError("original POD constants must be finite")
    return dict(initializer=_name(tensor.name), dtype="float32", shape=list(values.shape),
                checksum="sha256:" + hashlib.sha256(np.ascontiguousarray(values, dtype="<f4").tobytes()).hexdigest())


def _stamp_saved_gnn(root, path, order, run_id, model, *, pod_payload=None):
    """Annotate this executor's new export; never called by the read-only reader."""
    import numpy as np
    import onnx

    from dsnnml.domain.gnn_architecture import STRUCTURAL_FIELDS

    derived = "component_definition" in _nodes(order)["PODReducer"].get("parameters", {})
    definition = _saved_definition(order, derived=derived)
    structure = {key: getattr(model.config, key) for key in STRUCTURAL_FIELDS}
    if (_canonical(getattr(model.config, "component_definition", None)) != _canonical(definition)
            or _canonical(structure) != _canonical({key: definition["architecture"][key] for key in STRUCTURAL_FIELDS})
            or not model._pod_attached):
        raise ValueError("saved GNN definition differs from original executing model")
    receipt = _observe(root, Path(path).absolute().relative_to(root).as_posix(), MAX_MODEL_BYTES)
    payload = _read_pinned(root, receipt, MAX_MODEL_BYTES)
    _onnx_signature(payload, dynamic_batch=True)
    exported = onnx.load_model_from_string(payload)
    if any(p.key in {SAVED_GNN_FACTS_KEY, DERIVED_POD_FACTS_KEY} for p in exported.metadata_props):
        raise ValueError("saved GNN original export facts already exist")

    def pin(array):
        actual = array.detach().cpu().numpy()
        if actual.dtype != np.float32 or not np.isfinite(actual).all():
            raise ValueError("original attached POD must be finite float32")
        matches = [t for t in exported.graph.initializer if t.data_type == onnx.TensorProto.FLOAT
                   and list(t.dims) == list(actual.shape) and np.array_equal(onnx.numpy_helper.to_array(t), actual)]
        if len(matches) != 1:
            raise ValueError("original attached POD must match one exact exported constant")
        return _tensor_description(matches[0])

    modes, field_dim = model.config.pod_modes, model.field_dim
    if tuple(model.basis.shape) != (field_dim, modes) or tuple(model.field_mean.shape) != (field_dim,):
        raise ValueError("original attached POD dimensions differ")
    facts = dict(order_checksum=_digest(order), source_run_id=run_id,
                 graph_checksum="sha256:" + hashlib.sha256(exported.graph.SerializeToString()).hexdigest(),
                 gnn_definition=definition, gnn_structure=structure,
                 pod=dict(n_modes=modes, field_dim=field_dim, basis_transpose=pin(model.basis.t()),
                          field_mean=pin(model.field_mean)))
    if derived:
        from dsnnml.domain.pod_identity import validate_pod_identity

        pod_definition = _derived_definition(order)
        validate_pod_identity(pod_payload, expected_definition=pod_definition)
        configuration = pod_payload["config"]
        _check_derived_configuration(pod_definition, configuration, facts["pod"], model.config.output_variables)
        for key, actual in (("basis", model.basis), ("field_mean", model.field_mean)):
            original = pod_payload["state_dict"][key].detach().cpu().numpy()
            if original.dtype != np.float32 or not np.array_equal(original, actual.detach().cpu().numpy()):
                raise ValueError("derived POD original payload differs from attached model")
        facts.update(pod_definition=pod_definition, pod_configuration=configuration)
    raw = _canonical(facts)
    if len(raw) > MAX_METADATA_BYTES:
        raise ValueError("saved GNN original facts exceed bounded size")
    entry = exported.metadata_props.add()
    entry.key, entry.value = DERIVED_POD_FACTS_KEY if derived else SAVED_GNN_FACTS_KEY, raw.decode("utf-8")
    Path(path).write_bytes(exported.SerializeToString())


def _saved_facts(payload, order, run_id, description):
    import onnx

    from dsnnml.domain.gnn_architecture import STRUCTURAL_FIELDS, gnn_architecture_plan

    derived = "component_definition" in _nodes(order)["PODReducer"].get("parameters", {})
    definition = _saved_definition(order, derived=derived)
    exported = onnx.load_model_from_string(payload)  # Signature/external-tensor validation already ran.
    fact_key = DERIVED_POD_FACTS_KEY if derived else SAVED_GNN_FACTS_KEY
    other_key = SAVED_GNN_FACTS_KEY if derived else DERIVED_POD_FACTS_KEY
    if any(p.key == other_key for p in exported.metadata_props):
        raise ValueError("original POD/GNN facts cannot be relabelled across scopes")
    entries = [p.value for p in exported.metadata_props if p.key == fact_key]
    if len(entries) != 1 or len(entries[0].encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError("saved GNN requires unique original export facts")
    facts = json.loads(entries[0])
    keys = {"order_checksum", "source_run_id", "graph_checksum", "gnn_definition", "gnn_structure", "pod"}
    if derived:
        keys.update({"pod_definition", "pod_configuration"})
    if (type(facts) is not dict or set(facts) != keys or _canonical(facts).decode("utf-8") != entries[0]
            or facts["order_checksum"] != _digest(order) or facts["source_run_id"] != run_id
            or _canonical(facts["gnn_definition"]) != _canonical(definition)
            or _canonical(facts["gnn_structure"]) != _canonical({key: definition["architecture"][key] for key in STRUCTURAL_FIELDS})
            or facts["graph_checksum"] != "sha256:" + hashlib.sha256(exported.graph.SerializeToString()).hexdigest()):
        raise ValueError("saved GNN facts differ from original order/model")
    pod = facts["pod"]
    field_dim = description["inference"]["outputs"][0]["shape"][1]
    if (type(pod) is not dict or set(pod) != {"n_modes", "field_dim", "basis_transpose", "field_mean"}
            or type(pod["field_dim"]) is not int or pod["field_dim"] != field_dim
            or type(pod["n_modes"]) is not int or not 1 <= pod["n_modes"] <= field_dim):
        raise ValueError("saved GNN original POD dimensions are invalid")
    topology = description["topology"]
    gnn_architecture_plan(definition, cond_dim=len(description["variables"]["inputs"]),
                          n_rings=topology["n_rings"], n_sectors=topology["n_sectors"],
                          n_vars=len(description["variables"]["outputs"]), pod_modes=pod["n_modes"])
    for role, shape in (("basis_transpose", [pod["n_modes"], field_dim]), ("field_mean", [field_dim])):
        expected = pod[role]
        if type(expected) is not dict or set(expected) != {"initializer", "dtype", "shape", "checksum"}:
            raise ValueError("invalid original POD tensor identity")
        tensors = [t for t in exported.graph.initializer if t.name == expected["initializer"]]
        if (len(tensors) != 1 or _canonical(expected.get("shape")) != _canonical(shape)
                or _canonical(_tensor_description(tensors[0])) != _canonical(expected)):
            raise ValueError("original POD identity differs from exported constants")
    result = {key: facts[key] for key in ("gnn_definition", "gnn_structure", "pod", "graph_checksum")}
    if derived:
        pod_definition = _derived_definition(order)
        if _canonical(facts["pod_definition"]) != _canonical(pod_definition):
            raise ValueError("derived POD definition differs from original order")
        _check_derived_configuration(pod_definition, facts["pod_configuration"], pod, description["variables"]["outputs"])
        result.update(pod_definition=pod_definition, pod_configuration=facts["pod_configuration"])
    return result


def _nodes(order):
    nodes = order["recipe_snapshot"]["nodes"]
    result = {}
    for node in nodes:
        component = node["component"]
        if component == "PINNConstraint":
            continue
        if component not in {"PODReducer", "GNNTopologyModel", "PODDecoder"} or component in result:
            raise ValueError("graph field metadata requires the explicit field graph")
        result[component] = node
    if set(result) != {"PODReducer", "GNNTopologyModel", "PODDecoder"}:
        raise ValueError("graph field metadata requires POD/GNN/decoder")
    return result


def _description(order, model_bytes):
    nodes = _nodes(order)
    parameters = nodes["GNNTopologyModel"].get("parameters", {})
    defaults = gnn_defaults()
    sizes = [parameters.get(k, defaults[k]) for k in ("n_rings", "n_sectors")]
    if any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("graph field metadata requires positive topology dimensions")
    rings, sectors = sizes
    names = []
    for key in ("condition_variables", "field_variables"):
        raw = parameters.get(key)
        if type(raw) is not list or not raw:
            raise ValueError("graph field metadata requires ordered variable names")
        names.append(_optional_names([_name(v).strip() for v in raw], len(raw)))
    inputs, outputs = names
    if parameters.get("n_vars", len(outputs)) != len(outputs):
        raise ValueError("graph field metadata variable count differs")
    source_data, unit_maps = {}, []
    for component, port in (("PODReducer", "snapshots"), ("GNNTopologyModel", "conditions")):
        key = nodes[component]["node_id"] + "." + port
        ref = order["data_bindings"][key]
        identity = {k: ref[k] for k in ("artifact_id", "version", "checksum")}
        for k in ("artifact_id", "version"):
            _name(identity[k])
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", identity["checksum"]):
            raise ValueError("graph field metadata source digest is invalid")
        source_data[key] = identity
        units = ref.get("metadata", {}).get("variable_units", {})
        if type(units) is not dict:
            raise ValueError("graph field metadata units require an explicit mapping")
        for name, unit in units.items():
            _name(name)
            _name(unit)
        unit_maps.append(units)
    if len({_digest(v) for v in source_data.values()}) != 1 or unit_maps[0] != unit_maps[1]:
        raise ValueError("graph field metadata requires aligned source identities and units")
    inference = dict(inputs=[dict(name="cond", dtype="float32", shape=["batch", len(inputs)])],
                     outputs=[dict(name="field", dtype="float32", shape=["batch", rings * sectors * len(outputs)])],
                     state="none", batch_axis=0, input_normalization="none", pod_decode="embedded", spatial_lift="none")
    if _onnx_signature(model_bytes, dynamic_batch=True) != (inference["inputs"], inference["outputs"]):
        raise ValueError("graph field metadata differs from actual ONNX signature")
    return dict(source_data=source_data,
                topology=dict(kind="annulus_index_grid", n_rings=rings, n_sectors=sectors,
                              node_count=rings * sectors, node_index="ring * n_sectors + sector",
                              layout="node_major_variable_minor", physical_coordinates=None, coordinate_unit=None,
                              position_encoding="embedded_dimensionless_r_norm_sin_theta_cos_theta"),
                variables=dict(inputs=inputs, outputs=outputs, names_source="recipe",
                               input_units=[unit_maps[0].get(n) for n in inputs],
                               output_units=[unit_maps[0].get(n) for n in outputs]),
                inference=inference)


def _value(root, model_path, order, source_run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", order.get("order_id", "")):
        raise ValueError("graph field metadata requires original order identity")
    relative = Path(model_path).absolute().relative_to(root).as_posix()
    receipt = _observe(root, relative, MAX_MODEL_BYTES)
    payload = _read_pinned(root, receipt, MAX_MODEL_BYTES)
    description = _description(order, payload)
    saved = "component_definition" in _nodes(order)["GNNTopologyModel"].get("parameters", {})
    derived = "component_definition" in _nodes(order)["PODReducer"].get("parameters", {})
    if derived and not saved:
        raise ValueError("derived POD description requires saved GNN")
    if saved:
        description.update(_saved_facts(payload, order, source_run_id, description))
    else:
        import onnx

        if any(p.key in {SAVED_GNN_FACTS_KEY, DERIVED_POD_FACTS_KEY}
               for p in onnx.load_model_from_string(payload).metadata_props):
            raise ValueError("saved GNN original facts cannot be relabelled as preset delivery")
    version = "v3" if derived else "v2" if saved else "v1"
    return dict(schema_version="graph-field-inference-metadata-" + version, component="GNNTopologyModel",
                source_run_id=source_run_id, order_id=order["order_id"], order_checksum=_digest(order),
                model={key: receipt[key] for key in ("size_bytes", "checksum")}, **description)


def validate_graph_metadata(*, root, model_path, order, source_run_id, receipt):
    """Verify original bytes and actual export without reading the training data."""
    root = Path(root)
    if type(receipt) is not dict or receipt.get("path") != FILENAME:
        raise ValueError("graph field metadata requires the original owner receipt")
    payload = _read_pinned(root, receipt, MAX_METADATA_BYTES)
    try:
        value = json.loads(payload)
        if _canonical(value) != payload or payload != _canonical(_value(root, model_path, order, source_run_id)):
            raise ValueError("graph field metadata differs from original order/model")
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("graph field metadata description is invalid") from exc
    return value


def write_graph_metadata(context, *, model_path, model, pod_payload=None):
    """Write original preset/saved-GNN facts; no old metadata or model backfill."""
    runtime = context.runtime
    order = runtime.metadata.get("production_order")
    if order is None:
        return None
    nodes = _nodes(order)
    if (any(node.get("parameters", {}).get("incremental") is not None for node in nodes.values())
            or nodes["PODDecoder"].get("parameters", {}).get("component_definition") is not None):
        return None  # Independent custom/candidate delivery qualification remains pending.
    saved = "component_definition" in nodes["GNNTopologyModel"].get("parameters", {})
    if "component_definition" in nodes["PODReducer"].get("parameters", {}) and not saved:
        return None
    if saved and (str(runtime.device) != "cpu" or order.get("initialization_policy") != "fresh"
                  or order.get("requested_delivery_format") != "onnx" or order.get("training_control")):
        return None
    for component, port in (("PODReducer", "snapshots"), ("GNNTopologyModel", "conditions")):
        ref = order["data_bindings"][nodes[component]["node_id"] + "." + port]
        version = ref.get("version")
        if not isinstance(version, str) or not version.strip() or not ref.get("checksum"):
            return None  # Local orders need not qualify for remote delivery metadata.
    root = runtime.local_workspace()
    if saved:
        _stamp_saved_gnn(root, model_path, order, runtime.run_id, model, pod_payload=pod_payload)
    value = _value(root, model_path, order, runtime.run_id)
    topology, variables = value["topology"], value["variables"]
    config = model.config
    if (config.n_rings != topology["n_rings"] or config.n_sectors != topology["n_sectors"]
            or config.cond_dim != len(variables["inputs"]) or config.n_vars != len(variables["outputs"])
            or config.input_variables != variables["inputs"] or config.output_variables != variables["outputs"]):
        raise ValueError("graph field metadata differs from executing model")
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.domain.field_geometry import MAX_FIELD_BYTES

    source = ArtifactRef.from_value(runtime.metadata["source_artifact"])
    identity = {key: getattr(source, key) for key in ("artifact_id", "version", "checksum")}
    if any(v != identity for v in value["source_data"].values()):
        raise ValueError("graph field metadata source differs from original order")
    path = source.local_path()
    if _observe(path.parent, path.name, MAX_FIELD_BYTES)["checksum"] != source.checksum:
        raise ValueError("graph field metadata source changed during execution")
    payload = _canonical(value)
    if len(payload) > MAX_METADATA_BYTES:
        raise ValueError("graph field metadata exceeds bounded delivery size")
    with (root / FILENAME).open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return _observe(root, FILENAME, MAX_METADATA_BYTES)
