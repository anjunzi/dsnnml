"""Bounded non-executable discrete POD package, loaded without fitting.

The caller must obtain the expected SHA256 from a trusted registry. Checksums
bind supplied provenance; they do not certify experiment declarations or quality.
"""

import hashlib
import io
import json
import re
import zipfile

import numpy as np

from .pod_identification import _IdentifiedPOD
from .pod_projection_artifact import _coordinates, _json, _keys, _text

_NAMES = ("basis", "mean", "A", "B", "drift", "C", "D", "output_offset")
_LIMIT = 16 * 1024 * 1024


def build_identification_artifact(model, report):
    """Package a service-owned model/report; no filesystem or fitting side effects."""
    if not isinstance(model, _IdentifiedPOD):
        raise ValueError("需要已辨识的离散POD模型。")
    entries, descriptors = {}, {}
    for name in _NAMES:
        array = getattr(model, name)
        raw = array.astype("<f8").tobytes()
        entries[name + ".bin"] = raw
        descriptors[name] = {"shape": list(array.shape), "sha256": hashlib.sha256(raw).hexdigest()}
    manifest = {"contract": "pod-identified-discrete-v1", "dtype": "float64-le", "arrays": descriptors,
                "sample_period_seconds": model.sample_period_seconds,
                "identification_identity_sha256": model.identity_sha256, "report": report}
    entries["manifest.json"] = _json(manifest)
    if len(entries["manifest.json"]) > 2 * 1024 * 1024 or sum(map(len, entries.values())) > _LIMIT - 4096:
        raise ValueError("辨识制品超过有界大小。")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, raw in entries.items():
            archive.writestr(zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), raw)
    result = stream.getvalue()
    load_identification_artifact(result, expected_sha256=hashlib.sha256(result).hexdigest())
    return result


def load_identification_artifact(raw, *, expected_sha256):
    """Validate the trusted immutable bytes, restore read-only operators, no fit."""
    if (not isinstance(raw, bytes) or not 0 < len(raw) <= _LIMIT
            or not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None
            or hashlib.sha256(raw).hexdigest() != expected_sha256):
        raise ValueError("辨识制品大小或可信摘要不匹配。")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            names = {name + ".bin" for name in _NAMES} | {"manifest.json"}
            if (len(infos) != len(names) or {entry.filename for entry in infos} != names
                    or any(entry.compress_type != zipfile.ZIP_STORED or entry.flag_bits & 1 for entry in infos)
                    or sum(entry.file_size for entry in infos) > _LIMIT
                    or archive.getinfo("manifest.json").file_size > 2 * 1024 * 1024):
                raise ValueError("辨识制品成员、压缩方式或大小无效。")
            encoded = archive.read("manifest.json")
            manifest = json.loads(encoded)
            if _json(manifest) != encoded:
                raise ValueError("辨识清单必须规范JSON，无重复键/非有限值。")
            _keys(manifest, ("contract", "dtype", "arrays", "sample_period_seconds", "identification_identity_sha256", "report"))
            if manifest["contract"] != "pod-identified-discrete-v1" or manifest["dtype"] != "float64-le":
                raise ValueError("辨识制品合同不受支持。")
            _keys(manifest["arrays"], _NAMES)
            arrays = {}
            for name in _NAMES:
                item = manifest["arrays"][name]
                _keys(item, ("shape", "sha256"))
                shape = item["shape"]
                if (not isinstance(shape, list) or len(shape) != (1 if name in {"mean", "drift", "output_offset"} else 2)
                        or any(type(size) is not int or not 1 <= size <= 2048 for size in shape)):
                    raise ValueError("辨识数组形状无效。")
                data = archive.read(name + ".bin")
                if len(data) != int(np.prod(shape)) * 8 or hashlib.sha256(data).hexdigest() != item["sha256"]:
                    raise ValueError("辨识数组载荷与长度/摘要不一致。")
                arrays[name] = np.frombuffer(data, dtype="<f8").reshape(shape)
                if not np.isfinite(arrays[name]).all():
                    raise ValueError("辨识算子必须有限。")
        n, r = arrays["basis"].shape
        m, p = arrays["B"].shape[1], arrays["C"].shape[0]
        shapes = {"mean": (n,), "A": (r, r), "B": (r, m), "drift": (r,),
                  "C": (p, r), "D": (p, m), "output_offset": (p,)}
        if (not 1 <= r <= min(n, 256) or m > 128 or p > 512 or n * r * r > 50000000
                or any(arrays[name].shape != shape for name, shape in shapes.items())
                or not np.allclose(arrays["basis"].T @ arrays["basis"], np.eye(r), rtol=0, atol=1e-5)):
            raise ValueError("辨识算子维数、基底或预算无效。")
        dt, identity = manifest["sample_period_seconds"], manifest["identification_identity_sha256"]
        if (isinstance(dt, bool) or not isinstance(dt, (int, float)) or not np.isfinite(dt) or dt <= 0
                or not isinstance(identity, str) or re.fullmatch(r"[0-9a-f]{64}", identity) is None):
            raise ValueError("辨识周期或来源数值身份无效。")
        report = manifest["report"]
        if (report["contract"] != "pod-identification-execution-v1"
                or report["fit"]["identity_sha256"] != identity
                or report["fit"]["sample_period_seconds"] != dt or report["fit"]["scope"] != "training_only"
                or not report["training"] or not report["evaluation"]):
            raise ValueError("辨识来源报告与模型身份不一致。")
        _text(report["coordinate_frame"])
        _keys(report["coordinates"], ("states", "controls", "outputs"))
        for axis, count in (("states", n), ("controls", m), ("outputs", p)):
            _coordinates(report["coordinates"][axis], count)
        sources = [report["basis"]] + report["training"] + [entry["source"] for entry in report["evaluation"]]
        for index, source in enumerate(sources):
            _keys(source, ("artifact_id", "version", "checksum", "metadata"))
            _text(source["artifact_id"])
            _text(source["version"])
            if (not isinstance(source["checksum"], str)
                    or re.fullmatch(r"sha256:[0-9a-f]{64}", source["checksum"]) is None
                    or source["metadata"]["coordinate_frame"] != report["coordinate_frame"]
                    or any(source["metadata"][axis] != report["coordinates"][axis]
                           for axis in (("states",) if index == 0 else ("states", "controls", "outputs")))):
                raise ValueError("辨识来源摘要或物理坐标与交付报告不一致。")
        for entry in report["evaluation"]:
            if entry["metrics"]["identification_identity_sha256"] != identity:
                raise ValueError("验收报告不属于当前辨识模型。")
    except (zipfile.BadZipFile, KeyError, TypeError, UnicodeError, OverflowError) as exc:
        raise ValueError("辨识制品结构无效。") from exc
    model = _IdentifiedPOD(*(arrays[name] for name in _NAMES), float(dt), identity)
    manifest["artifact_sha256"] = expected_sha256
    return model, manifest
