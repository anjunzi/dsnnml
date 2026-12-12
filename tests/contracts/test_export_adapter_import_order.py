"""Movable operational adapters must remain free of native import side effects."""

import subprocess
import sys
from pathlib import Path


def test_importing_export_adapter_does_not_initialize_native_libraries():
    source = (
        "import sys\n"
        "import dsnnml.export.torchscript\n"
        "native = [name for name in ('torch', 'onnx', 'onnxruntime', 'numpy') if name in sys.modules]\n"
        "assert not native, native\n"
        "assert callable(dsnnml.export.torchscript.torchscript_export)\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", source],
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_importing_path_adapter_preserves_host_and_pathlib_without_native_libraries():
    source = (
        "import os, pathlib, sys\n"
        "environment, directory = dict(os.environ), os.getcwd()\n"
        "path_type, path_open, path_stat = pathlib.Path, pathlib.Path.open, pathlib.Path.stat\n"
        "import dsnnml._paths as adapter\n"
        "native = [name for name in ('torch', 'onnx', 'onnxruntime', 'numpy') if name in sys.modules]\n"
        "assert not native, native\n"
        "assert dict(os.environ) == environment and os.getcwd() == directory\n"
        "assert pathlib.Path is path_type and pathlib.Path.open is path_open and pathlib.Path.stat is path_stat\n"
        "assert all(callable(getattr(adapter, name)) for name in "
        "('io_path', 'plain_path', 'is_relative_to', 'is_reparse_point'))\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", source],
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
