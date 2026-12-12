"""Shared owned-process observations and retained-byte checks; no pytest."""

import hashlib
import os
import time
from pathlib import Path

from dsnnml._paths import io_path


def _await(predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.05)
    return bool(predicate())


def _observe_node(pid):
    """Read-only process observation pinned to a handle or Linux start identity."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
        assert handle, "test child must be alive before parent exit"
        def running():
            result = kernel.WaitForSingleObject(wintypes.HANDLE(handle), 0)
            assert result in (0, 258), result
            return result == 258
        return running, lambda: kernel.CloseHandle(wintypes.HANDLE(handle))
    path = Path("/proc") / str(pid) / "stat"
    def identity():
        try:
            fields = path.read_text().rsplit(") ", 1)[1].split()
            return fields[0], fields[19]
        except (FileNotFoundError, ProcessLookupError):
            return None
    original = identity()
    assert original and original[0] != "Z"
    def running():
        current = identity()
        return current is not None and current[1] == original[1] and current[0] != "Z"
    return running, lambda: None


def _preserved_files(root):
    # Retained source checkpoints and partial delivery are never rewritten by retry.
    directories = [root / "checkpoints", root / "cnn", root / "onnx", *root.glob(".cnn-delivery-*")]
    paths = [path for directory in directories if directory.is_dir()
             for path in directory.rglob("*") if path.is_file()]
    if (root / "card.json").is_file():
        paths.append(root / "card.json")
    return {path.relative_to(root).as_posix(): hashlib.sha256(io_path(path).read_bytes()).hexdigest()
            for path in paths}
