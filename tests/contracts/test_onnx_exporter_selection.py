"""A Torch upgrade must not silently switch the established ONNX exporter."""

import ast
from pathlib import Path


def test_all_production_torch_exports_explicitly_keep_torchscript():
    root = Path(__file__).resolve().parents[2]
    exports = []
    for path in sorted((root / "dsnnml").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "torchscript_export":
                exports.append((path.relative_to(root).as_posix(), node))
    assert exports, "the production exporter scan must not be empty"
    implicit = [
        f"{path}:{node.lineno}"
        for path, node in exports
        if not any(
            kw.arg == "dynamo" and isinstance(kw.value, ast.Constant) and kw.value.value is False
            for kw in node.keywords
        )
    ]
    assert not implicit, f"exports must explicitly preserve dynamo=False: {implicit}"


def test_only_adapter_calls_global_torch_export():
    root = Path(__file__).resolve().parents[2] / "dsnnml"
    callers = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            if (isinstance(fn, ast.Attribute) and fn.attr == "export"
                    and isinstance(fn.value, ast.Attribute) and fn.value.attr == "onnx"
                    and isinstance(fn.value.value, ast.Name) and fn.value.value.id == "torch"):
                callers.append(path.relative_to(root).as_posix())
    assert callers == ["export/torchscript.py"]
