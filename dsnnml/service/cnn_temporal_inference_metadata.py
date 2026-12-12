"""Original frozen-CNN export facts and receipt-bound, source-free validation.

Only new exports are annotated. An annotation or a self-supplied checksum is
not publication authority; callers retain the original worker's independent
receipt. No old file, source, checkpoint or training state is repaired here.
"""

import json
import math
import os
import re
from pathlib import Path

from dsnnml.domain.cnn_geometry import layout, spatial_shape
from dsnnml.domain.cnn_temporal_graph import validate_cnn_temporal_graph
from dsnnml.service.field_inference_metadata import (
    FILENAME,
    MAX_METADATA_BYTES,
    MAX_MODEL_BYTES,
    _canonical,
    _digest,
    _name,
    _onnx_signature,
    _read_pinned,
)
from dsnnml.service.s3_publication_intent import _observe

FACTS_KEY = "dsnnml.cnn_temporal.original_fit.v1"
VARIANT_FACTS_KEY = "dsnnml.cnn_temporal.original_fit.v2"
SAVED_LSTM_FACTS_KEY = "dsnnml.cnn_temporal.original_fit.v3"
SOURCE_EVIDENCE_KEYS = {"contract", "source_job_id", "node_id", "order_sha256", "model_sha256",
    "checkpoint_sha256", "stage_sha256", "execution_fingerprint", "source_dataset_sha256",
    "structure", "input_mean", "input_scale", "feature_contract"}


def _validate_variant_evidence(evidence, source, parameters, *, require_custom=True):
    """Validate original source facts without reopening its files or tensors."""
    from dsnnml.domain.cnn_features import cnn_feature_contract

    if (type(evidence) is not dict or set(evidence) != SOURCE_EVIDENCE_KEYS
            or evidence["contract"] != "cnn-temporal-source-v1"
            or _digest(evidence) != "sha256:" + source["source_identity"]
            or any(evidence[k] != v for k, v in source.items() if k != "source_identity")):
        raise ValueError("custom CNN original source evidence identity differs")
    _name(evidence["node_id"])
    if not isinstance(evidence["execution_fingerprint"], str) or not re.fullmatch(
            "[0-9a-f]{64}", evidence["execution_fingerprint"]):
        raise ValueError("invalid custom CNN execution identity")
    structure = evidence["structure"]
    if not isinstance(structure, dict) or require_custom and "component_definition" not in structure:
        raise ValueError("v2 requires an original custom CNN definition")
    feature = cnn_feature_contract(structure)
    if (_canonical(feature) != _canonical(evidence["feature_contract"])
            or spatial_shape(structure) != spatial_shape(parameters)
            or structure["input_variables"] != parameters["input_variables"]):
        raise ValueError("custom CNN source structure differs from temporal data")
    for key in ("input_mean", "input_scale"):
        values = evidence[key]
        if (not isinstance(values, list) or len(values) != len(parameters["input_variables"])
                or any(type(v) not in (int, float) or not math.isfinite(v)
                       or (key == "input_scale" and v <= 0) for v in values)):
            raise ValueError("invalid original CNN normalization")


def eligible_order(order, *, saved_lstm=False):
    """A generation scope, not a service submission or recovery permit."""
    if (not isinstance(order, dict) or order.get("initialization_policy") != "fresh"
            or order.get("requested_delivery_format") != "onnx"
            or order.get("training_control")):
        return None
    raw = order["recipe_snapshot"]
    source = next(n for n in raw["nodes"] if n["component"] == "CNNFieldEncoder")["parameters"]
    graph = validate_cnn_temporal_graph(raw, source_job_id=source["source_job_id"])
    if not saved_lstm and graph["nodes"][1]["parameters"].get("component_definition") is not None:
        return None
    key = graph["nodes"][0]["node_id"] + ".training_data"
    ref = order["data_bindings"][key]
    if not isinstance(ref.get("version"), str) or not ref["version"].strip():
        return None
    return graph, key, ref


def stamp_cnn_temporal_export(path, *, order, stage, fit, model_identity):
    """Annotate this new private ONNX before it is evaluated or committed."""
    selected = eligible_order(order, saved_lstm=True)
    if selected is None:
        return False
    import onnx
    import torch

    from dsnnml.service.cnn_temporal_delivery import _read
    from dsnnml.service.cnn_temporal_source import load_cnn_temporal_source

    graph, _, ref = selected
    root = Path(path).parent.parent
    source = graph["nodes"][0]["parameters"]
    params = graph["metadata"]["cnn_temporal_data"]
    if (any(t.device.type != "cpu" for t in fit.model.state_dict().values())
            or fit.context.get("initialization") != {"policy": "fresh", "order_id": order["order_id"]}
            or params != stage.data.parameters or stage.descriptor["parameters"] != params
            or ref["checksum"] != "sha256:" + stage.data.file_sha256
            or stage.descriptor["artifact_id"] != ref["artifact_id"]
            or stage.descriptor["dataset_version"] != ref["version"]
            or stage.descriptor["source_job_id"] != source["source_job_id"]
            or stage.descriptor["source_identity"] != source["expected_source_identity"]):
        raise ValueError("CNN temporal original fit differs from authoritative order")
    encoder, evidence = load_cnn_temporal_source(root.parent / source["source_job_id"], params,
        stage.data.file_sha256, expected_source_identity=source["expected_source_identity"])
    actual, original = fit.model.encoder.state_dict(), encoder.state_dict()
    if set(actual) != set(original) or any(not torch.equal(actual[k], v) for k, v in original.items()):
        raise ValueError("CNN temporal export encoder differs from the pinned source")
    cnn_source = {k: evidence[k] for k in ("source_job_id", "source_identity", "order_sha256",
        "model_sha256", "checkpoint_sha256", "source_dataset_sha256", "stage_sha256")}
    facts = dict(order_checksum=_digest(order), source_run_id=root.name,
                 cnn_source=cnn_source, dataset_identity=stage.data.identity,
                 dataset_checksum=ref["checksum"], model_identity=model_identity)
    facts_key = FACTS_KEY
    saved = "component_definition" in graph["nodes"][1]["parameters"]
    if "component_definition" in evidence["structure"] or saved:
        from dsnnml.domain.cnn_temporal_training import training_parameters, training_structure

        original = {key: evidence[key] for key in SOURCE_EVIDENCE_KEYS}
        _validate_variant_evidence(original, cnn_source, params, require_custom=not saved)
        facts.update(cnn_source_evidence=original,
                     lstm_structure=training_structure(graph["nodes"][1]["parameters"]))
        facts_key = VARIANT_FACTS_KEY
        if saved:
            definition = training_parameters(graph["nodes"][1]["parameters"])["component_definition"]
            actual_definition = training_parameters(fit.context["budget"]).get("component_definition")
            network = fit.model.network.config
            actual_structure = dict(hidden_dims=list(network.hidden_dims), dropout=float(network.dropout))
            if (_canonical(definition) != _canonical(actual_definition)
                    or _canonical(actual_structure) != _canonical(facts["lstm_structure"])):
                raise ValueError("saved LSTM definition differs from original fitted network")
            facts["lstm_definition"] = definition
            facts_key = SAVED_LSTM_FACTS_KEY
    payload = _read(path, MAX_MODEL_BYTES)
    _onnx_signature(payload, dynamic_batch=True)
    model = onnx.load_model_from_string(payload)
    if any(p.key in {FACTS_KEY, VARIANT_FACTS_KEY, SAVED_LSTM_FACTS_KEY} for p in model.metadata_props):
        raise ValueError("CNN temporal original export facts already exist")
    facts_raw = _canonical(facts)
    if len(facts_raw) > MAX_METADATA_BYTES:
        raise ValueError("CNN temporal original facts exceed bounded size")
    entry = model.metadata_props.add()
    entry.key, entry.value = facts_key, facts_raw.decode("utf-8")
    Path(path).write_bytes(model.SerializeToString())
    return True


def _facts(payload):
    import onnx

    _onnx_signature(payload, dynamic_batch=True)  # Reject external tensors first.
    entries = [p for p in onnx.load_model_from_string(payload).metadata_props
               if p.key in {FACTS_KEY, VARIANT_FACTS_KEY, SAVED_LSTM_FACTS_KEY}]
    if not entries:
        return None
    if len(entries) != 1:
        raise ValueError("CNN temporal original export facts must be unique")
    raw = entries[0].value
    if len(raw.encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError("CNN temporal original facts exceed bounded size")
    value = json.loads(raw)
    keys = {"order_checksum", "source_run_id", "cnn_source", "dataset_identity", "dataset_checksum", "model_identity"}
    if entries[0].key in {VARIANT_FACTS_KEY, SAVED_LSTM_FACTS_KEY}:
        keys.update({"cnn_source_evidence", "lstm_structure"})
    if entries[0].key == SAVED_LSTM_FACTS_KEY:
        keys.add("lstm_definition")
    if (type(value) is not dict or set(value) != keys
            or _canonical(value).decode("utf-8") != raw):
        raise ValueError("invalid CNN temporal original export facts")
    return value


def _value(root, model_path, order, source_run_id, *, allow_unstamped=False):
    selected = eligible_order(order, saved_lstm=True)
    if selected is None:
        raise ValueError("CNN temporal metadata requires a qualified original order")
    graph, key, ref = selected
    for identity in (order["order_id"], source_run_id):
        if not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", identity):
            raise ValueError("invalid CNN temporal order or Run identity")
    observed = _observe(root, Path(model_path).absolute().relative_to(root).as_posix(), MAX_MODEL_BYTES)
    payload = _read_pinned(root, observed, MAX_MODEL_BYTES)
    facts = _facts(payload)
    if facts is None and allow_unstamped:
        return None
    if facts is None or facts["order_checksum"] != _digest(order) or facts["source_run_id"] != source_run_id:
        raise ValueError("CNN temporal metadata requires original order-bound export")
    source = facts["cnn_source"]
    if (type(source) is not dict or set(source) != {"source_job_id", "source_identity", "order_sha256",
            "model_sha256", "checkpoint_sha256", "source_dataset_sha256", "stage_sha256"}
            or source["source_job_id"] != graph["nodes"][0]["parameters"]["source_job_id"]
            or source["source_identity"] != graph["nodes"][0]["parameters"]["expected_source_identity"]
            or facts["dataset_checksum"] != ref["checksum"]
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", facts["dataset_checksum"])
            or any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v)
                   for v in [facts["dataset_identity"], facts["model_identity"],
                             *(v for k, v in source.items() if k != "source_job_id")])):
        raise ValueError("CNN temporal original model/source/data identity is invalid")
    params = graph["metadata"]["cnn_temporal_data"]
    variant = "cnn_source_evidence" in facts
    saved = "component_definition" in graph["nodes"][1]["parameters"]
    if saved != ("lstm_definition" in facts):
        raise ValueError("original saved LSTM definition scope differs from order")
    if variant:
        from dsnnml.domain.cnn_temporal_training import training_parameters, training_structure

        _validate_variant_evidence(facts["cnn_source_evidence"], source, params, require_custom=not saved)
        if _canonical(facts["lstm_structure"]) != _canonical(training_structure(graph["nodes"][1]["parameters"])):
            raise ValueError("original LSTM structure differs from order")
        if saved and _canonical(facts["lstm_definition"]) != _canonical(
                training_parameters(graph["nodes"][1]["parameters"])["component_definition"]):
            raise ValueError("original saved LSTM definition differs from order")
    shape = list(spatial_shape(params))
    width = params["sequence_length"] * len(params["input_variables"]) * math.prod(shape)
    inference = dict(inputs=[dict(name="grid_history", dtype="float32", shape=["batch", width])],
        outputs=[dict(name="next_targets", dtype="float32", shape=["batch", len(params["target_variables"])])],
        state="none", batch_axis=0, flatten_order="time_then_" + layout(len(shape)),
        output_order="target_variable_order", encoder="frozen_embedded", normalization="embedded",
        native_reconstruction_requires_source=True, training_resume_supported=False)
    if _onnx_signature(payload, dynamic_batch=True) != (inference["inputs"], inference["outputs"]):
        raise ValueError("CNN temporal metadata differs from actual ONNX signature")
    identity = {k: ref[k] for k in ("artifact_id", "version", "checksum")}
    _name(identity["artifact_id"])
    _name(identity["version"])
    units = ref.get("metadata", {}).get("variable_units", {})
    if type(units) is not dict:
        raise ValueError("CNN temporal units require an explicit mapping")
    for name, unit in units.items():
        _name(name)
        _name(unit)
    version = "v3" if saved else "v2" if variant else "v1"
    value = dict(schema_version="cnn-temporal-inference-metadata-" + version, execution_shape="cnn_temporal_v1",
        source_run_id=source_run_id, order_id=order["order_id"], order_checksum=_digest(order),
        model={k: observed[k] for k in ("size_bytes", "checksum")}, model_identity=facts["model_identity"],
        cnn_source=source, source_data={key: identity}, dataset_identity=facts["dataset_identity"],
        geometry=dict(kind="fixed_regular_grid", spatial_shape=shape, physical_coordinates=None,
                      coordinate_unit=None, coordinate_system=None),
        variables=dict(inputs=params["input_variables"], targets=params["target_variables"],
                       input_units=[units.get(n) for n in params["input_variables"]],
                       target_units=[units.get(n) for n in params["target_variables"]], names_source="recipe"),
        temporal=dict(sequence_length=params["sequence_length"], sampling_interval=params["sample_period_seconds"],
                      time_unit="s", prediction_horizon_steps=1, training_window_stride=params["stride"],
                      mode="observed_history_one_step"), inference=inference)
    if variant:
        value.update(cnn_source_evidence=facts["cnn_source_evidence"], lstm_structure=facts["lstm_structure"])
    if saved:
        value["lstm_definition"] = facts["lstm_definition"]
    return value


def write_cnn_temporal_metadata(context, *, model_path):
    """New worker execution only; callers must not invoke for reused delivery."""
    order = context.runtime.metadata.get("production_order")
    if context.runtime.device != "cpu" or eligible_order(order, saved_lstm=True) is None:
        return None
    root = context.runtime.local_workspace()
    value = _value(root, model_path, order, context.runtime.run_id, allow_unstamped=True)
    if value is None:
        return None  # Unqualified/legacy export, never backfill.
    payload = _canonical(value)
    if len(payload) > MAX_METADATA_BYTES:
        raise ValueError("CNN temporal metadata exceeds bounded size")
    with (root / FILENAME).open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return _observe(root, FILENAME, MAX_METADATA_BYTES)


def validate_cnn_temporal_metadata(*, root, model_path, order, source_run_id, receipt):
    """Read original fixed bytes; no source/data loading, model training or writes."""
    root = Path(root)
    if type(receipt) is not dict or receipt.get("path") != FILENAME:
        raise ValueError("CNN temporal metadata requires the original owner receipt")
    payload = _read_pinned(root, receipt, MAX_METADATA_BYTES)
    try:
        value = json.loads(payload)
        if _canonical(value) != payload or payload != _canonical(_value(root, model_path, order, source_run_id)):
            raise ValueError("CNN temporal metadata differs from original order/model")
    except (KeyError, TypeError, IndexError, StopIteration, OverflowError) as exc:
        raise ValueError("invalid CNN temporal metadata description") from exc
    return value
