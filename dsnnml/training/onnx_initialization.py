"""Internal initialization packages. Call only in the bounded import worker.

Not a checkpoint, signature, training permit, or public upload format. Readers
require a digest obtained from trusted server storage, not from an upload itself.
Weights are raw bytes compared with a fresh source mapping, never unpickled.
"""

import hashlib
import io
import json
import zipfile

from dsnnml.training.onnx_cnn_mapping import _digest, map_cnn_weights
from dsnnml.training.onnx_import import OnnxImportError
from dsnnml.training.onnx_training_probe import run_training_probe

MAX_PACKAGE_BYTES = 64 * 1024 * 1024
CONTRACT = "onnx-cnn-initialization-v1"
NORMALIZED_CONTRACT = "onnx-cnn-normalized-initialization-v1"
FLAT_NORMALIZED_CONTRACT = "onnx-cnn-flat-normalized-initialization-v1"


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _require(condition):
    if not condition:
        raise OnnxImportError("ONNX_INITIALIZATION_INVALID", "导入初始化制品的身份、内容或结构无效。")


def _weights(state):
    entries, metadata = {}, []
    for index, name in enumerate(sorted(state)):
        value = state[name].detach().cpu().contiguous().numpy()
        path = f"weights/{index:03d}.bin"
        entries[path] = value.tobytes()
        metadata.append({"name": name, "path": path, "dtype": str(value.dtype), "shape": list(value.shape)})
    return entries, metadata


def build_initialization(raw, target, dataset_bytes, request, scratch, *, normalization_wrapper=False,
                         flattened_input=False):
    """Probe once, discard updates, and package a new mapping of original bytes."""
    mapping, equivalence, probe = run_training_probe(raw, target, dataset_bytes, request, scratch,
                                                     normalization_wrapper=normalization_wrapper,
                                                     flattened_input=flattened_input)
    repeated, state = map_cnn_weights(raw, target, normalization_wrapper=normalization_wrapper,
                                      flattened_input=flattened_input)
    _require(repeated == mapping and probe["restored_initial_state_sha256"] == mapping["mapped_state_sha256"])
    entries, weights = _weights(state)
    entries.update({"source.onnx": raw, "target.json": _json(target),
                    "evidence.json": _json({"mapping": mapping, "equivalence": equivalence, "probe": probe})})
    manifest = {
        "contract": CONTRACT, "kind": "import_initialization", "training_ready": False,
        "resume_supported": False, "normalization": "identity_preserve_source_semantics",
        "source_sha256": hashlib.sha256(raw).hexdigest(), "initial_state_sha256": mapping["mapped_state_sha256"],
        "weights": weights,
        "entries": {name: {"size": len(value), "sha256": hashlib.sha256(value).hexdigest()}
                    for name, value in entries.items()},
    }
    if normalization_wrapper:
        manifest.update(contract=NORMALIZED_CONTRACT, normalization="fixed_source_constants",
                        normalization_parameters=mapping["normalization"],
                        normalization_sha256=_digest(mapping["normalization"]),
                        loss="source_normalized_output_mse")
    if flattened_input:
        manifest.update(contract=FLAT_NORMALIZED_CONTRACT, input_layout=mapping["input_layout"],
                        input_layout_sha256=_digest(mapping["input_layout"]))
    entries["manifest.json"] = _json(manifest)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, value in sorted(entries.items()):
            archive.writestr(zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), value)
    package = output.getvalue()
    _require(len(package) <= MAX_PACKAGE_BYTES)
    return package, manifest


def load_initialization(package, expected_sha256, target, *, normalization_wrapper=False, flattened_input=False):
    """Validate trusted pinned bytes; return original mapped state, never probe state.

    Revalidates against the current mapper. An implementation change requires
    re-admission; no automatic compatibility or migration is implied.
    """
    _require(type(normalization_wrapper) is bool)
    _require(type(flattened_input) is bool and (not flattened_input or normalization_wrapper))
    _require(type(package) is bytes and len(package) <= MAX_PACKAGE_BYTES
             and hashlib.sha256(package).hexdigest() == expected_sha256)
    try:
        with zipfile.ZipFile(io.BytesIO(package)) as archive:
            infos = archive.infolist()
            names = [item.filename for item in infos]
            _require(3 < len(infos) <= 128 and len(set(names)) == len(names)
                     and sum(item.file_size for item in infos) <= MAX_PACKAGE_BYTES
                     and all(item.compress_type == zipfile.ZIP_STORED and not item.flag_bits & 1 for item in infos))
            _require({"manifest.json", "source.onnx", "target.json", "evidence.json"} <= set(names))
            _require(archive.getinfo("manifest.json").file_size <= 256 * 1024
                     and archive.getinfo("target.json").file_size <= 256 * 1024
                     and archive.getinfo("evidence.json").file_size <= 2 * 1024 * 1024)
            manifest = json.loads(archive.read("manifest.json"))
            expected_contract = NORMALIZED_CONTRACT if normalization_wrapper else CONTRACT
            if flattened_input:
                expected_contract = FLAT_NORMALIZED_CONTRACT
            expected_normalization = "fixed_source_constants" if normalization_wrapper else "identity_preserve_source_semantics"
            _require(manifest["contract"] == expected_contract and manifest["kind"] == "import_initialization"
                     and manifest["training_ready"] is False and manifest["resume_supported"] is False
                     and manifest["normalization"] == expected_normalization)
            _require(set(manifest["entries"]) == set(names) - {"manifest.json"})
            entries = {}
            for name, identity in manifest["entries"].items():
                value = archive.read(name)
                _require(len(value) == identity["size"] and hashlib.sha256(value).hexdigest() == identity["sha256"])
                entries[name] = value
        _require(entries["target.json"] == _json(target))
        mapping, state = map_cnn_weights(entries["source.onnx"], target, normalization_wrapper=normalization_wrapper,
                                         flattened_input=flattened_input)
        weights, metadata = _weights(state)
        _require(set(entries) == set(weights) | {"source.onnx", "target.json", "evidence.json"}
                 and metadata == manifest["weights"] and all(entries[key] == value for key, value in weights.items())
                 and manifest["source_sha256"] == mapping["source_sha256"]
                 and manifest["initial_state_sha256"] == mapping["mapped_state_sha256"])
        evidence = json.loads(entries["evidence.json"])
        _require(evidence["mapping"] == mapping
                 and evidence["probe"]["initial_state_sha256"] == mapping["mapped_state_sha256"]
                 and evidence["probe"]["restored_initial_state_sha256"] == mapping["mapped_state_sha256"]
                 and evidence["probe"]["probe_updates_discarded"] is True
                 and evidence["probe"]["training_probe_status"] == "passed"
                 and evidence["probe"]["equivalence_sha256"] == evidence["equivalence"]["equivalence_sha256"])
        if normalization_wrapper:
            probe, equivalence = evidence["probe"], evidence["equivalence"]
            contract_prefix = "onnx-cnn-flat-normalized" if flattened_input else "onnx-cnn-normalized"
            _require(manifest["normalization_parameters"] == mapping["normalization"]
                     and manifest["normalization_sha256"] == _digest(mapping["normalization"])
                     and probe["normalization_sha256"] == manifest["normalization_sha256"]
                     and probe["normalization"] == manifest["normalization"]
                     and probe["loss"] == manifest["loss"] == "source_normalized_output_mse"
                     and probe["contract"] == contract_prefix + "-training-probe-v1"
                     and equivalence["contract"] == contract_prefix + "-initial-equivalence-v1"
                     and probe["source_sha256"] == equivalence["source_sha256"] == mapping["source_sha256"]
                     and probe["mapping_sha256"] == equivalence["mapping_sha256"] == mapping["mapping_sha256"]
                     and equivalence["mapped_state_sha256"] == mapping["mapped_state_sha256"]
                     and equivalence["initial_equivalence_status"] == "passed"
                     and probe["training_ready"] is False and equivalence["training_ready"] is False)
        if flattened_input:
            layout_digest = _digest(mapping["input_layout"])
            # Canonical JSON retains integer/float distinctions that Python equality loses.
            _require(_digest(evidence["mapping"]) == _digest(mapping)
                     and _digest(manifest["input_layout"]) == layout_digest
                     and _digest(probe["input_layout"]) == layout_digest
                     and _digest(equivalence["input_layout"]) == layout_digest
                     and manifest["input_layout_sha256"] == probe["input_layout_sha256"] == layout_digest)
        return manifest, state
    except (ValueError, KeyError, TypeError, AttributeError, OSError, zipfile.BadZipFile) as exc:
        if isinstance(exc, OnnxImportError):
            raise
        raise OnnxImportError("ONNX_INITIALIZATION_INVALID", "无法读取导入初始化制品。") from exc
