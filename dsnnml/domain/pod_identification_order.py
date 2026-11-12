"""No-I/O structural admission for standalone sampled identification orders."""

import re

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.pod_identification_ports import identification_ports


def validate_pod_identification_order(profile, order):
    nodes = [node for node in profile.graph.nodes if node.component == "PODIdentification"]
    if not nodes:
        return
    node = nodes[0]
    groups = identification_ports(node.input_ports)
    bindings = order.get("data_bindings")
    if not isinstance(bindings, dict) or set(bindings) != {node.node_id + "." + port for port in node.input_ports}:
        raise ValueError("辨识订单必须精确绑定全部声明端口。")
    refs = {port: ArtifactRef.from_value(bindings[node.node_id + "." + port]) for port in node.input_ports}
    for port, ref in refs.items():
        contract = "pod-identification-basis-v1" if port == "basis" else "pod-identification-trajectory-v1"
        if (ref.kind != "dataset" or ref.format != "npz" or not ref.version.strip()
                or re.fullmatch(r"sha256:[0-9a-f]{64}", ref.checksum) is None
                or ref.metadata.get("contract_id") != contract):
            raise ValueError("辨识输入须固定版本/摘要并匹配专用合同。")
    basis = refs["basis"].metadata
    for role, ports in groups.items():
        for port in ports:
            meta = refs[port].metadata
            if (meta.get("role") != role or meta.get("states") != basis.get("states")
                    or meta.get("coordinate_frame") != basis.get("coordinate_frame")):
                raise ValueError("辨识端口角色或基底状态坐标不匹配。")
