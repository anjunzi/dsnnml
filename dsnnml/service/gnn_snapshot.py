"""Portable fixed-POD field inference state, not candidate admission or progress."""

import copy
import hashlib
import json
import math
import os
import re
import uuid

from dsnnml.domain.pod_identity import validate_pod_identity


def gnn_dataset_fingerprint(conditions, fields, train, validation, holdout, *, check=lambda: None):
    """Identify canonical arrays and their actual partition without consuming RNG."""
    import numpy as np

    arrays = (("conditions", conditions), ("fields", fields))
    for name, values in arrays:
        if (not isinstance(values, np.ndarray) or values.dtype != np.float32
                or values.ndim != 2 or min(values.shape) < 1):
            raise ValueError("invalid canonical field array: " + name)
    count = len(conditions)
    if len(fields) != count or count < 4:
        raise ValueError("field arrays must align and retain three partitions")
    splits = (("train", train), ("validation", validation), ("holdout", holdout))
    for name, indices in splits:
        if (not isinstance(indices, np.ndarray) or indices.dtype != np.int64 or indices.ndim != 1
                or len(indices) < (2 if name == "train" else 1)
                or np.any(indices < 0) or np.any(indices >= count)):
            raise ValueError("invalid field partition: " + name)
    if not np.array_equal(np.sort(np.concatenate([indices for _, indices in splits])), np.arange(count)):
        raise ValueError("field partitions must be disjoint and complete")

    def identify(items, selector=None):
        digest = hashlib.sha256(b"graph-field-arrays-v1\0")
        for name, values in items:
            shape = values.shape if selector is None else (len(selector), values.shape[1])
            metadata = json.dumps([name, list(shape)], separators=(",", ":")).encode()
            digest.update(len(metadata).to_bytes(8, "little"))
            digest.update(metadata)
            batch = max(1, 262144 // max(1, math.prod(values.shape[1:])))
            for start in range(0, shape[0], batch):
                check()
                block = values[start:start + batch] if selector is None else values[selector[start:start + batch]]
                if not np.isfinite(block).all():
                    raise ValueError("field fingerprint requires finite arrays")
                digest.update(block.astype("<i8" if values.dtype == np.int64 else "<f4", copy=False).tobytes(order="C"))
        return digest.hexdigest()

    return {"kind": "graph-field-arrays-v1", "sha256": identify(arrays),
            "training_sha256": identify(arrays, train), "split_sha256": identify(splits)}


def _same(left, right):
    try:
        return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return False


def validate_gnn_snapshot(payload, expected_config, expected_state, physics, *,
                          require_physics_contract=False, check=lambda: None):
    """Pure validation; expected state may be meta, but all payload tensors are CPU.

    Physics describes saved inference provenance only. Accepting this snapshot
    does not grant permission to fine-tune with those constraints.
    """
    import torch

    from dsnnml.models.gnn_topology import build_annulus_graph, build_neighbor_index

    if (not isinstance(payload, dict) or payload.get("schema_version") != "1.0"
            or payload.get("component") != "GNNTopologyModel" or payload.get("kind") != "inference_snapshot"
            or payload.get("resume_supported") is not False
            or payload.get("topology") != "annulus-ring-major-v1"
            or payload.get("normalization_policy") != "raw_conditions_pod_centered_fields"):
        raise ValueError("not a versioned fixed-POD GNN snapshot")
    if not _same(payload.get("config"), expected_config):
        raise ValueError("GNN structure or variable identity mismatch")
    integer_fields = ("n_rings", "n_sectors", "cond_dim", "pod_modes", "n_vars", "field_dim",
                      "hidden_dim", "n_layers", "n_heads")
    if (any(type(expected_config.get(key)) is not int or expected_config[key] < 1 for key in integer_fields)
            or expected_config.get("aggregator") not in {"sage", "gat"}
            or type(expected_config.get("dropout")) is not float or not 0 <= expected_config["dropout"] < 1
            or type(expected_config.get("attn_leaky_slope")) is not float
            or not math.isfinite(expected_config["attn_leaky_slope"]) or expected_config["attn_leaky_slope"] <= 0
            or (expected_config["aggregator"] == "gat" and expected_config["hidden_dim"] % expected_config["n_heads"])):
        raise ValueError("invalid resolved GNN configuration")
    for key, width in (("input_variables", expected_config["cond_dim"]), ("output_variables", expected_config["n_vars"])):
        names = expected_config[key]
        if (not isinstance(names, list) or len(names) != width
                or any(not isinstance(name, str) or not name.strip() or name != name.strip() for name in names)
                or len(set(names)) != len(names)):
            raise ValueError("invalid GNN variable identity")
    if (not isinstance(physics, dict) or set(physics) != {"enabled", "equations", "lambda_pde"}
            or type(physics.get("enabled")) is not bool or not isinstance(physics.get("equations"), list)
            or any(not isinstance(name, str) or not name.strip() or name != name.strip() for name in physics["equations"])
            or len(set(physics["equations"])) != len(physics["equations"])
            or type(physics.get("lambda_pde")) is not float or not math.isfinite(physics["lambda_pde"])
            or physics["lambda_pde"] < 0 or not _same(payload.get("physics"), physics)):
        raise ValueError("invalid GNN physics provenance")
    if require_physics_contract or "physics_contract" in payload:
        from dsnnml.training.fixed_field_physics import FixedFieldPhysics

        rules = FixedFieldPhysics(
            physics, n_rings=expected_config["n_rings"], n_sectors=expected_config["n_sectors"],
            n_vars=expected_config["n_vars"],
        )
        rules.validate_manifest(payload.get("physics_contract"))
    fingerprint = payload.get("dataset_fingerprint")
    if (not isinstance(fingerprint, dict) or set(fingerprint) != {"kind", "sha256", "training_sha256", "split_sha256"}
            or fingerprint.get("kind") != "graph-field-arrays-v1"
            or any(not isinstance(fingerprint.get(key), str) or not re.fullmatch("[0-9a-f]{64}", fingerprint[key])
                   for key in ("sha256", "training_sha256", "split_sha256"))):
        raise ValueError("invalid GNN dataset fingerprint")
    state = payload.get("state_dict")
    if not isinstance(state, dict) or set(state) != set(expected_state):
        raise ValueError("invalid GNN tensor keys")
    for name, value in state.items():
        check()
        reference = expected_state[name]
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.layout != torch.strided
                or value.shape != reference.shape or value.dtype != reference.dtype
                or (name != "nbr_mask" and not torch.isfinite(value).all())):
            raise ValueError("invalid GNN tensor: " + name)
    graph = build_annulus_graph(expected_config["n_rings"], expected_config["n_sectors"])
    fixed = {"adjacency": graph.adjacency, "node_pos": graph.node_pos}
    if expected_config["aggregator"] == "gat":
        fixed["nbr_idx"], fixed["nbr_mask"] = build_neighbor_index(expected_config["n_rings"], expected_config["n_sectors"])
    for name, reference in fixed.items():
        if not torch.equal(state[name], reference):
            raise ValueError("invalid fixed GNN topology: " + name)
    dimension, modes = expected_config["field_dim"], expected_config["pod_modes"]
    if dimension != expected_config["n_rings"] * expected_config["n_sectors"] * expected_config["n_vars"]:
        raise ValueError("GNN field dimension does not match topology")
    pod_config = {"field_dim": dimension, "n_modes": modes, "field_variables": expected_config["output_variables"]}
    validate_gnn_pod(payload.get("pod"), pod_config, inference_state=state, check=check)
    return state


def validate_gnn_pod(pod, pod_config, *, inference_state=None, check=lambda: None):
    """Validate a frozen POD for snapshot inheritance or full-field projection.

    This verifies numerical/coordinate integrity, not its provenance or binding
    to an ONNX model. Callers must obtain it from the pinned parent snapshot.
    """
    import torch

    if (not isinstance(pod_config, dict) or set(pod_config) != {"field_dim", "n_modes", "field_variables"}
            or any(type(pod_config.get(key)) is not int or pod_config[key] < 1 for key in ("field_dim", "n_modes"))
            or pod_config["n_modes"] > pod_config["field_dim"]
            or not isinstance(pod_config.get("field_variables"), list) or not pod_config["field_variables"]
            or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in pod_config["field_variables"])
            or len(set(pod_config["field_variables"])) != len(pod_config["field_variables"])):
        raise ValueError("invalid expected GNN POD configuration")
    dimension, modes = pod_config["field_dim"], pod_config["n_modes"]
    required = {"config", "state_dict", "fit_report"}
    if (not isinstance(pod, dict) or not required <= set(pod)
            or set(pod) - required - {"component_definition"} or not _same(pod.get("config"), pod_config)):
        raise ValueError("invalid GNN POD configuration")
    validate_pod_identity(pod)
    pod_state = pod["state_dict"]
    shapes = {"field_mean": (dimension,), "basis": (dimension, modes), "explained_var": (modes,)}
    if not isinstance(pod_state, dict) or set(pod_state) != set(shapes):
        raise ValueError("invalid GNN POD tensor keys")
    for name, shape in shapes.items():
        value = pod_state[name]
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.layout != torch.strided
                or value.dtype != torch.float32 or value.shape != shape or not torch.isfinite(value).all()):
            raise ValueError("invalid GNN POD tensor: " + name)
        if inference_state is not None and name in {"field_mean", "basis"} and not torch.equal(value, inference_state[name]):
            raise ValueError("GNN and POD inference state disagree")
    basis = pod_state["basis"]
    # Column blocks avoid allocating a full modes-by-modes Gram matrix.
    for start in range(0, modes, 64):
        check()
        stop = min(start + 64, modes)
        gram = basis.T @ basis[:, start:stop]
        reference = torch.zeros_like(gram)
        reference[torch.arange(start, stop), torch.arange(stop - start)] = 1
        if not torch.allclose(gram, reference, rtol=1e-4, atol=1e-4):
            raise ValueError("GNN POD basis must be orthonormal")
    explained = pod_state["explained_var"]
    report = pod["fit_report"]
    if (not isinstance(report, dict)
            or set(report) != {"field_dim", "n_modes", "n_snapshots", "energy_captured", "compress_ratio", "singular_values"}
            or type(report.get("field_dim")) is not int or report["field_dim"] != dimension
            or type(report.get("n_modes")) is not int or report["n_modes"] != modes
            or type(report.get("n_snapshots")) is not int or report["n_snapshots"] < 2
            or type(report.get("energy_captured")) is not float or not math.isfinite(report["energy_captured"])
            or not 0 <= report["energy_captured"] <= 1.00001
            or type(report.get("compress_ratio")) is not float or report["compress_ratio"] != modes / dimension
            or not isinstance(report.get("singular_values"), list) or len(report["singular_values"]) != modes
            or any(type(value) is not float or not math.isfinite(value) or value < 0 for value in report["singular_values"])
            or not (explained >= 0).all() or not (explained <= 1.00001).all()
            or not math.isclose(float(explained.sum()), report["energy_captured"], rel_tol=1e-5, abs_tol=1e-6)):
        raise ValueError("invalid GNN POD fit report")
    return pod_state


def save_gnn_snapshot(path, model, pod_payload, dataset_fingerprint, physics, *,
                      physics_contract=None, check=lambda: None):
    """Atomically save inference state; preserve any prior file on failure.

    A caller using FixedFieldPhysics may supply its actual training manifest.
    Never synthesize this evidence from equation names for historical models.
    Validation establishes consistency, not authenticity or candidate admission.
    """
    import torch

    check()
    if not model._pod_attached:
        raise ValueError("GNN inference snapshot requires attached POD")

    def clone(state):
        return {name: value.detach().cpu().clone() for name, value in state.items()}

    config = copy.deepcopy(vars(model.config))
    payload = {"schema_version": "1.0", "component": "GNNTopologyModel", "kind": "inference_snapshot",
               "resume_supported": False, "topology": "annulus-ring-major-v1",
               "normalization_policy": "raw_conditions_pod_centered_fields", "config": config,
               "state_dict": clone(model.state_dict()), "physics": copy.deepcopy(physics),
               "dataset_fingerprint": copy.deepcopy(dataset_fingerprint),
               "pod": {"config": copy.deepcopy(pod_payload["config"]),
                       "state_dict": clone(pod_payload["state_dict"]),
                       "fit_report": copy.deepcopy(pod_payload["fit_report"])}}
    if "component_definition" in pod_payload:
        payload["pod"]["component_definition"] = copy.deepcopy(pod_payload["component_definition"])
    if physics_contract is not None:
        payload["physics_contract"] = copy.deepcopy(physics_contract)
    validate_gnn_snapshot(payload, config, model.state_dict(), physics, check=check)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary)
        check()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
