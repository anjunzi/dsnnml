"""Build offline design metadata via AST only; never import algorithms or Torch.

--check is read-only. Without it only the named generated reference JS is written.
This is not a replacement for the runtime capability/preflight endpoints.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dsnnml/domain/component_registry.py"
OUTPUT = ROOT / "design/prototype/component-catalog.js"
DESIGN = {
    "ResNet18ImageClassifier": ("resnet_image.py", [], "固定 ResNet-18：RGB 32×32 → 四组残差块 → 全局平均池化 → 100类 logits；仅 Linux CPU 本地训练，不支持架构派生"),
    "ModalTruncationCompensator": ("transition_layer.py", [], "固定POD低阶系数→三层前馈网络→高阶系数；独立CPU补偿，不是全场重建，不支持架构派生"),
    "PODIdentification": ("reduction/pod_identification.py", [], "固定基底与训练轨迹→离散仿射最小二乘辨识；独立轨迹验收，不支持架构派生"),
    "PODProjection": ("reduction/pod_projection.py", [], "连续源算子与固定POD基底→仿射投影及固定周期推进；无拟合，不支持架构派生"),
    "CNNFieldEncoder": ("cnn_field.py", ["channels", "kernel_size"], "Conv2d→BatchNorm2d→ReLU重复；GAP→flatten→单Linear；无Dropout"),
    "LSTMBlackbox": ("lstm_blackbox.py", ["hidden_dims", "dropout"], "单向LSTM堆叠→层间Dropout→output_proj；归一化buffer；attention需显式启用，不由字段存在推断已启用"),
    "GNNTopologyModel": ("gnn_topology.py", ["hidden_dim", "n_layers", "dropout", "aggregator"], "固定环面拓扑/位置→input_proj→SAGE或GAT聚合→ReLU/Dropout→全局均值→readout；输出POD系数"),
    "TransformerAnomalyDetector": ("transformer_anomaly.py", ["d_model", "n_heads", "n_layers", "ffn_dim", "dropout"], "input_proj→正弦buffer+可学习位置→双向TransformerEncoder(GELU,norm_first)→output_proj；离线重构异常检测"),
    "SACAgent": ("drl/sac.py", ["hidden"], "Actor双Linear/ReLU→mean/log_std；双Critic及目标网络、温度；交付Actor，不是训练超参控制器"),
    "PODReducer": ("reduction/pod.py", ["energy_threshold", "n_modes"], "训练快照中心化/SVD拟合→固定basis投影；field_mean/basis为buffer，不是神经网络层"),
    "PODDecoder": ("reduction/pod.py", [], "固定POD系数乘basis转置+field_mean；沿用上游坐标，不能另拟合基底"),
    "DMDReducer": ("reduction/dmd.py", ["n_modes", "dt", "energy_threshold"], "相邻快照SVD/低维动力算子→模态/特征值/幅值；按dt解释频率；非卷积/注意力网络"),
    "KrylovReducer": ("reduction/krylov.py", ["order", "expansion_point"], "LTI状态空间矩阵→Krylov投影→降阶A/B/C/D；不是任意源模型采样器"),
    "BalancedTruncationReducer": ("reduction/balanced_truncation.py", ["order"], "稳定LTI的Gramian平衡截断；实际输入/稳定性要求仍由算法校验"),
    "RBFLifter": ("reduction/rbf.py", ["c", "ridge"], "坐标/fit样本拟合RBF升维算子→固定线性空间重构；source/target坐标和lift_operator为buffer"),
    "PINNConstraint": ("pinn_framework.py", ["equations", "lambda_pde", "weight_strategy"], "训练约束，附着target_node；不是可独立推理的网络，不创建数据边"),
    "FieldSurrogate": ("field_surrogate.py", [], "固定POD+LSTM+RBF时序场代理；产品归模板，保留固定执行器"),
    "JointTemporalField": ("joint_temporal.py", [], "固定POD+LSTM+残差解码联合训练；产品归模板，保留固定执行器"),
}


def kw(call):
    return {item.arg: item.value for item in call.keywords}


def literal(fields, name, default):
    return ast.literal_eval(fields[name]) if name in fields else default


def registry_tree():
    """Resolve only the two imported string constants, never execute registry code."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    image = ast.parse(SOURCE.with_name("image_classification.py").read_text(encoding="utf-8"))
    constants = {target.id: node.value for node in image.body if isinstance(node, ast.Assign)
                 for target in node.targets if isinstance(target, ast.Name)
                 and target.id in {"COMPONENT", "SHAPE"} and isinstance(node.value, ast.Constant)
                 and isinstance(node.value.value, str)}
    aliases = {alias.asname or alias.name: constants[alias.name] for node in tree.body
               if isinstance(node, ast.ImportFrom) and node.module == "dsnnml.domain.image_classification"
               and not node.level for alias in node.names if alias.name in constants}

    class ResolveImageNames(ast.NodeTransformer):
        def visit_Name(self, node):
            return aliases.get(node.id, node) if isinstance(node.ctx, ast.Load) else node

    return ResolveImageNames().visit(tree)


def build():
    items = []
    for call in ast.walk(registry_tree()):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "ComponentCapability":
            continue
        fields = kw(call)
        name = literal(fields, "component", "")
        filename, editable, summary = DESIGN[name]
        source_path = "dsnnml/models/" + filename
        types = literal(fields, "parameter_types", {})
        defaults = literal(fields, "default_parameters", {}) if editable else {}
        contracts = []
        for contract in fields.get("node_contracts", ast.Tuple(elts=[])).elts:
            values = kw(contract)
            record = {"id": literal(values, "contract_id", ""),
                      "execution_shapes": literal(values, "execution_shapes", []),
                      "recipe_ids": literal(values, "recipe_ids", [])}
            for direction in ("input_ports", "output_ports"):
                record[direction] = [{"name": ast.literal_eval(p.args[0]), "kind": ast.literal_eval(p.args[1]),
                                      "format": ast.literal_eval(p.args[2])}
                                     for p in values.get(direction, ast.Tuple(elts=[])).elts]
            contracts.append(record)
        items.append({"id": name, "name": literal(fields, "display_name", name),
                      "kind": literal(fields, "kind", ""),
                      "classification": "template" if name in ("FieldSurrogate", "JointTemporalField") else "component",
                      "source_path": source_path, "source_sha256": hashlib.sha256((ROOT / source_path).read_bytes()).hexdigest(),
                      "summary_zh": summary, "parameter_types": types,
                      "design_supported": name not in ("ResNet18ImageClassifier", "ModalTruncationCompensator",
                                                       "PODIdentification", "PODProjection"),
                      "design_fields": [key for key in editable if key in types],
                      "design_defaults": {key: defaults[key] for key in editable if key in defaults and key in types},
                      "contracts": contracts, "runtime_validation": "not_run"})
    data = {"schema_version": "1.0", "role": "offline_reference", "source": "dsnnml/domain/component_registry.py",
            "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(), "items": items}
    return ("// Generated by scripts/build_reference_catalog.py; do not edit.\n"
            "(function(root){ const catalog = " + json.dumps(data, ensure_ascii=False, indent=2)
            + "; if(typeof module !== 'undefined' && module.exports) module.exports=catalog;"
            " else root.DSNNMLReferenceCatalog=catalog; })(globalThis);\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = build()
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding="utf-8") != content:
            raise SystemExit("Reference catalog differs from source; regenerate and review.")
        print("Reference catalog matches AST and source hashes (no runtime imports).")
    else:
        OUTPUT.write_text(content, encoding="utf-8")
        print("Generated " + str(OUTPUT.relative_to(ROOT)))
