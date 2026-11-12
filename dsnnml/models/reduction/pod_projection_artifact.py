"""Bounded, non-pickle POD projection package with explicit coordinate provenance.

Versions and units are provider declarations, not physical certification.
The trusted package SHA256 must come from the caller's trusted registry.
"""

import hashlib
import io
import json
import re
import zipfile

import numpy as np
import torch

from .pod import PODReducer, PODReducerConfig
from .pod_projection import project_pod_lti
from .state_space import StateSpaceModel

_LIMIT = 64 * 1024 * 1024
_NAMES = ("A", "B", "C", "D", "basis", "mean")
_CONTRACT = "pod-source-projection-v1"


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _keys(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("投影制品字段缺失或包含未支持字段。")


def _text(value):
    if not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > 128:
        raise ValueError("版本、坐标及单位须为非空、无首尾空格的短文本。")


def _coordinates(value, count):
    if not isinstance(value, list) or len(value) != count:
        raise ValueError("有序坐标数量必须与数值维度相同。")
    for entry in value:
        _keys(entry, ("name", "unit"))
        _text(entry["name"])
        _text(entry["unit"])
    if len({entry["name"] for entry in value}) != count:
        raise ValueError("同一物理轴的坐标名不得重复。")


def _metadata(source, basis, n, m, p):
    _keys(source, ("version", "coordinate_frame", "states", "controls", "outputs"))
    _keys(basis, ("version", "coordinate_frame", "states"))
    for item in (source, basis):
        _text(item["version"])
        _text(item["coordinate_frame"])
        _coordinates(item["states"], n)
    _coordinates(source["controls"], m)
    _coordinates(source["outputs"], p)
    if source["states"] != basis["states"] or source["coordinate_frame"] != basis["coordinate_frame"]:
        raise ValueError("源算子与基底必须使用相同有序状态、单位及坐标系；不自动重排或换算。")


def build_pod_projection_artifact(system, pod, *, sample_period_seconds, source_metadata, basis_metadata):
    """Return owned ZIP bytes. No filesystem write, registration, or training."""
    # Validate numerics through the same interface used for online computation.
    rom = project_pod_lti(system, pod, sample_period_seconds=sample_period_seconds)
    _metadata(source_metadata, basis_metadata, len(rom.mean), rom.B.shape[1], rom.C.shape[0])
    arrays = [value.detach().numpy() for value in (system.A, system.B, system.C, system.D)]
    arrays += [rom.basis, rom.mean]
    entries, descriptors = {}, {}
    for name, array in zip(_NAMES, arrays):
        raw = np.asarray(array, dtype="<f8").tobytes(order="C")
        entries[name + ".bin"] = raw
        descriptors[name] = {"shape": list(array.shape), "sha256": hashlib.sha256(raw).hexdigest()}
    manifest = {"contract": _CONTRACT, "source": source_metadata, "basis": basis_metadata,
                "sample_period_seconds": rom.sample_period_seconds, "time_unit": "s",
                "control_hold": "zero_order", "output_alignment": "interval_start",
                "dtype": "float64-le", "arrays": descriptors,
                "numeric_identity_sha256": rom.identity_sha256}
    entries["manifest.json"] = _json(manifest)
    if len(entries["manifest.json"]) > 2 * 1024 * 1024 or sum(map(len, entries.values())) > _LIMIT - 4096:
        raise ValueError("投影制品超过有界大小。")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, raw in entries.items():
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            archive.writestr(info, raw)
    result = stream.getvalue()
    # Read back from bytes, detecting changed inputs rather than publishing a
    # package whose recorded projection does not match its source matrices.
    load_pod_projection_artifact(result, expected_sha256=hashlib.sha256(result).hexdigest())
    return result


def load_pod_projection_artifact(raw, *, expected_sha256):
    """Verify bounded raw arrays and rebuild dynamics; return (ROM, manifest).

    Never trust stored derived operators, execute pickle, extract files or fit.
    Package checksum binds source/basis versions, ordered units and all bytes.
    """
    if (not isinstance(raw, bytes) or len(raw) > _LIMIT
            or not isinstance(expected_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None
            or hashlib.sha256(raw).hexdigest() != expected_sha256):
        raise ValueError("投影制品大小或可信SHA256不匹配。")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            expected = {name + ".bin" for name in _NAMES} | {"manifest.json"}
            if (len(infos) != len(expected) or {item.filename for item in infos} != expected
                    or any(item.compress_type != zipfile.ZIP_STORED or item.flag_bits & 1 for item in infos)
                    or sum(item.file_size for item in infos) > _LIMIT
                    or archive.getinfo("manifest.json").file_size > 2 * 1024 * 1024):
                raise ValueError("投影制品目录、压缩方式或大小不受支持。")
            encoded = archive.read("manifest.json")
            manifest = json.loads(encoded)
            if _json(manifest) != encoded:
                raise ValueError("投影清单须使用规范JSON，禁止重复键或非有限值。")
            _keys(manifest, ("contract", "source", "basis", "sample_period_seconds", "time_unit",
                             "control_hold", "output_alignment", "dtype", "arrays", "numeric_identity_sha256"))
            if (manifest["contract"] != _CONTRACT or manifest["dtype"] != "float64-le"
                    or manifest["time_unit"] != "s" or manifest["control_hold"] != "zero_order"
                    or manifest["output_alignment"] != "interval_start"):
                raise ValueError("投影制品合同或时间语义不受支持。")
            _keys(manifest["arrays"], _NAMES)
            arrays = {}
            for name in _NAMES:
                descriptor = manifest["arrays"][name]
                _keys(descriptor, ("shape", "sha256"))
                shape = descriptor["shape"]
                if (not isinstance(shape, list) or len(shape) != (1 if name == "mean" else 2)
                        or any(type(size) is not int or not 1 <= size <= 2048 for size in shape)):
                    raise ValueError("投影数组形状无效。")
                data = archive.read(name + ".bin")
                if len(data) != int(np.prod(shape)) * 8 or hashlib.sha256(data).hexdigest() != descriptor["sha256"]:
                    raise ValueError("投影数组长度或摘要不一致。")
                arrays[name] = np.frombuffer(data, dtype="<f8").reshape(shape).copy()
    except (zipfile.BadZipFile, KeyError, TypeError, UnicodeError, OverflowError) as exc:
        raise ValueError("投影制品结构无效。") from exc
    n, r = arrays["basis"].shape
    _metadata(manifest["source"], manifest["basis"], n, arrays["B"].shape[1], arrays["C"].shape[0])
    system = StateSpaceModel(*(arrays[name] for name in _NAMES[:4]))
    pod = PODReducer(PODReducerConfig(n, r)).double()
    pod.basis = torch.from_numpy(arrays["basis"])
    pod.field_mean = torch.from_numpy(arrays["mean"])
    rom = project_pod_lti(system, pod, sample_period_seconds=manifest["sample_period_seconds"])
    if rom.identity_sha256 != manifest["numeric_identity_sha256"]:
        raise ValueError("投影源数值身份不一致。")
    manifest["artifact_sha256"] = expected_sha256
    return rom, manifest
