"""Internal, read-only POD projection evaluation over pinned local artifacts.

Not an HTTP route or production admission policy. Existing graph executors are
unchanged. The caller must supply authorized artifact references.
"""

import copy
import hashlib
import io
import re
import zipfile
from urllib.parse import urlparse

import numpy as np

from dsnnml._paths import io_path, plain_path
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.models.reduction.pod_projection_artifact import load_pod_projection_artifact
from dsnnml.service.pod_projection_contracts import npz_spec


def _reference(raw, kind, format_name):
    ref = ArtifactRef.from_value(copy.deepcopy(raw))
    if (ref.kind != kind or ref.format != format_name or not ref.version.strip()
            or re.fullmatch(r"sha256:[0-9a-f]{64}", ref.checksum) is None):
        raise ValueError("POD投影输入须包含明确类型、格式、版本和小写SHA256。")
    return ref


def _read(ref, limit, *, read_guard=None):
    parsed = urlparse(ref.uri)
    drive = re.match(r"^[A-Za-z]:[\\/]", ref.uri)
    if (ref.uri.startswith(("\\\\", "//")) or parsed.netloc
            or not drive and parsed.scheme not in ("", "file")):
        raise ValueError("POD投影只读取已授权且已物化的本地文件，不读取远程或网络共享。")
    try:
        path = ref.local_path(verify_checksum=False)
        if (path is None or not path.is_absolute() or plain_path(io_path(path).resolve(strict=True)) != path
                or not io_path(path).is_file() or not 0 < io_path(path).stat().st_size <= limit):
            raise ValueError("POD投影文件路径或大小不符合合同。")
        if read_guard is not None:
            read_guard(path)
        try:
            with io_path(path).open("rb") as stream:
                raw = stream.read(limit + 1)
        finally:
            if read_guard is not None:
                read_guard(path)
    except OSError as exc:
        raise ValueError("POD投影本地输入不可读。") from exc
    if len(raw) > limit or "sha256:" + hashlib.sha256(raw).hexdigest() != ref.checksum:
        raise ValueError("POD投影输入字节与绑定摘要不一致或超过大小预算。")
    return raw


def _trajectory(raw):
    return _contract_npz(raw, "pod-projection-trajectory-v1")


def _contract_npz(raw, contract_id):
    spec = npz_spec(contract_id)
    return _numeric_npz(raw, spec["dimensions"], **{key: spec[key] for key in ("byte_limit", "element_limit", "axis_limit")})


def _numeric_npz(raw, dimensions, *, byte_limit, element_limit, axis_limit, preserve_dtype=False):
    """Inspect bounded NPY headers before allocating; shared by two real inputs."""
    names = set(dimensions)
    if not 0 < len(raw) <= byte_limit:
        raise ValueError("POD数值NPZ大小超出限制。")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            if (len(infos) != len(names) or {item.filename for item in infos} != {name + ".npy" for name in names}
                    or any(item.compress_type != zipfile.ZIP_STORED or item.flag_bits & 1 for item in infos)
                    or sum(item.file_size for item in infos) > byte_limit):
                raise ValueError("POD输入须为合同指定数组的未压缩NPZ，展开大小不可超过限制。")
            arrays = {}
            total = 0
            for name in sorted(names):
                stream = io.BytesIO(archive.read(name + ".npy"))
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("仅支持NPY 1/2实数数组。")
                ndim = dimensions[name]
                if (len(shape) != ndim or any(type(size) is not int or not 1 <= size <= axis_limit for size in shape)
                        or dtype.kind not in "fiu" or dtype.itemsize > 8):
                    raise ValueError("POD轨迹数组形状或类型无效，不加载对象数组。")
                count = 1
                for size in shape:
                    count *= size
                total += count
                if total > element_limit:
                    raise ValueError("POD输入超过元素预算。")
                data = stream.read()
                if len(data) != count * dtype.itemsize:
                    raise ValueError("POD轨迹NPY载荷与声明形状不一致。")
                array = np.frombuffer(data, dtype=dtype).reshape(shape, order="F" if fortran else "C")
                if not np.isfinite(array).all():
                    raise ValueError("POD轨迹数组必须有限。")
                arrays[name] = array.copy() if preserve_dtype else array.astype(np.float64, copy=True)
            return arrays
    except (zipfile.BadZipFile, EOFError, KeyError) as exc:
        raise ValueError("POD轨迹NPZ结构无效。") from exc


def load_projection_trajectory(trajectory, *, source_metadata, states, rank, inputs, outputs,
                               sample_period_seconds, expected_projection_sha256=None):
    """Check pinned trajectory declarations, geometry/time and rollout budgets.

    Without an expected bundle digest only the declaration syntax is checked;
    no projection or numerical qualification is performed by this reader.
    """
    import math

    from dsnnml.domain.fixed_pod_geometry import (
        projection_dimensions_valid,
        projection_rollout_cost,
    )
    from dsnnml.models.reduction.pod_identification import _times

    if (not projection_dimensions_valid(states, rank, inputs, outputs)
            or isinstance(sample_period_seconds, bool)
            or not isinstance(sample_period_seconds, (int, float))
            or not math.isfinite(sample_period_seconds) or sample_period_seconds <= 0):
        raise ValueError("投影轨迹维度或采样周期无效。")
    ref = _reference(trajectory, "dataset", "npz")
    digest = ref.metadata.get("projection_sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("投影轨迹必须声明固定投影摘要。")
    expected = {"contract_id": "pod-projection-trajectory-v1",
                "projection_sha256": digest if expected_projection_sha256 is None else expected_projection_sha256,
                **{key: source_metadata[key] for key in ("coordinate_frame", "states", "controls", "outputs")},
                "time_unit": "s", "control_hold": "zero_order", "output_alignment": "interval_start"}
    if ref.metadata != expected:
        raise ValueError("轨迹必须绑定一致的坐标顺序/单位/坐标系、时间语义及指定投影摘要。")
    arrays = _trajectory(_read(ref, 32 * 1024 * 1024))
    count = arrays["controls"].shape[0]
    shapes = dict(initial_state=(states,), controls=(count, inputs), times_seconds=(count + 1,),
                  reference_states=(count + 1, states), reference_outputs=(count, outputs))
    if not 1 <= count <= 10000 or any(arrays[key].shape != value for key, value in shapes.items()):
        raise ValueError("投影参考轨迹必须为T控制/T+1状态/T输出，与源及基底维度一致。")
    _times(arrays["times_seconds"], count, sample_period_seconds)
    if not np.array_equal(arrays["initial_state"], arrays["reference_states"][0]):
        raise ValueError("投影参考轨迹首行必须与初态一致。")
    cost = projection_rollout_cost(count, states, rank, inputs, outputs)
    if cost["return_elements"] > 1024 * 1024 or cost["multiply_adds"] > 50000000:
        raise ValueError("投影轨迹超过原返回元素或推进运算预算。")
    return dict(reference=ref, arrays=arrays, budget={**cost, "return_element_limit": 1024 * 1024,
                "multiply_add_limit": 50000000})


def evaluate_pod_projection(projection, trajectory):
    """Read pinned snapshots, bind physical declarations, evaluate without writes."""
    projection_ref = _reference(projection, "model", "zip")
    data_ref = _reference(trajectory, "dataset", "npz")
    if projection_ref.metadata != {"contract_id": "pod-source-projection-v1"}:
        raise ValueError("投影制品metadata须声明唯一受支持合同。")
    rom, manifest = load_pod_projection_artifact(_read(projection_ref, 64 * 1024 * 1024),
                                                expected_sha256=projection_ref.checksum[7:])
    source = manifest["source"]
    loaded = load_projection_trajectory(data_ref.to_dict(), source_metadata=source,
        states=len(rom.mean), rank=len(rom.A), inputs=rom.B.shape[1], outputs=rom.C.shape[0],
        sample_period_seconds=rom.sample_period_seconds, expected_projection_sha256=manifest["artifact_sha256"])
    arrays = loaded["arrays"]
    report = rom.evaluate_trajectory(**arrays)
    return {"contract": "pod-projection-evaluation-v1", "metrics": report,
            "projection": {"artifact_id": projection_ref.artifact_id, "version": projection_ref.version,
                           "checksum": projection_ref.checksum},
            "trajectory": {"artifact_id": data_ref.artifact_id, "version": data_ref.version,
                           "checksum": data_ref.checksum},
            "coordinates": {key: copy.deepcopy(source[key]) for key in ("states", "controls", "outputs")},
            "source_version": source["version"], "basis_version": manifest["basis"]["version"],
            "sample_period_seconds": rom.sample_period_seconds,
            "description_zh": "仅所给固定坐标轨迹的自由预测误差，不证明稳定性或业务达标。"}
