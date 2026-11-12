"""Structural binding admission before reserving a POD projection order/Run."""

import re

from dsnnml.domain.artifacts import ArtifactRef


def validate_pod_projection_order(profile, order):
    nodes = [node for node in profile.graph.nodes if node.component == "PODProjection"]
    if not nodes:
        return
    prefix = nodes[0].node_id + "."
    bindings = order.get("data_bindings")
    if not isinstance(bindings, dict) or set(bindings) != {prefix + name for name in ("source", "basis", "trajectory")}:
        raise ValueError("PODProjection必须精确绑定source/basis/trajectory三份数据。")
    refs = {name: ArtifactRef.from_value(bindings[prefix + name]) for name in ("source", "basis", "trajectory")}
    expected = {"source": "pod-continuous-source-v1", "basis": "pod-fixed-basis-v1", "trajectory": "pod-projection-trajectory-v1"}
    for name, ref in refs.items():
        if (ref.kind != "dataset" or ref.format != "npz" or not ref.version.strip()
                or re.fullmatch(r"sha256:[0-9a-f]{64}", ref.checksum) is None
                or ref.metadata.get("contract_id") != expected[name]):
            raise ValueError("PODProjection来源需匹配专用合同、版本及SHA256。")
    source, basis, trajectory = (refs[name].metadata for name in ("source", "basis", "trajectory"))
    if (set(source) != {"contract_id", "coordinate_frame", "states", "controls", "outputs"}
            or set(basis) != {"contract_id", "coordinate_frame", "states"}
            or set(trajectory) != {"contract_id", "coordinate_frame", "states", "controls", "outputs",
                                  "projection_sha256", "time_unit", "control_hold", "output_alignment"}
            or any(basis[key] != source[key] for key in ("coordinate_frame", "states"))
            or any(trajectory[key] != source[key] for key in ("coordinate_frame", "states", "controls", "outputs"))
            or trajectory["time_unit"] != "s" or trajectory["control_hold"] != "zero_order"
            or trajectory["output_alignment"] != "interval_start"
            or not isinstance(trajectory["projection_sha256"], str)
            or re.fullmatch(r"[0-9a-f]{64}", trajectory["projection_sha256"]) is None):
        raise ValueError("PODProjection坐标、单位、固定制品身份或时间声明不一致。")
