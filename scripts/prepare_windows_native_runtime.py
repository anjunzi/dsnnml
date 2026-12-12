"""Explicit Windows Python 3.8 native-runtime preparation, not service startup.

Only two reviewed wheel-bundled runtimes are eligible. Never downloads, copies,
deletes or modifies system DLLs. A prepared environment still needs acceptance.
Reused only for these exact reviewed DLLs; never retarget their hashes blindly.
Local preparation does not close WIN01 or grant production qualification.
"""

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

TARGETS = {
    "Lib/site-packages/pyarrow/msvcp140.dll":
        "10ddff48d704c6007e4c2d53fb4856b5e5e79479503366236246a323aaa76e9d",
    "Lib/site-packages/pandas/_libs/window/msvcp140.dll":
        "9fee6f36547d6f6ea7ca0338655555dba6bb0f798bc60334d29b94d1547da4da",
}
SUFFIX = ".dsnnml-preserved"


def owned_path(root, relative):
    path = root / relative
    for candidate in (path, *path.parents):
        if candidate == root:
            break
        if candidate.exists() or candidate.is_symlink():
            info = candidate.lstat()
            if candidate.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400:
                raise ValueError("links/reparse points are not allowed")
    if root not in path.resolve().parents:
        raise ValueError("target escapes environment")
    return path


def inspect(root):
    rows = []
    for relative, expected in TARGETS.items():
        original = owned_path(root, relative)
        backup = owned_path(root, relative + SUFFIX)
        if original.exists() == backup.exists():
            raise ValueError("exactly one original or preserved DLL must exist")
        present = original if original.exists() else backup
        if not present.is_file() or present.stat().st_nlink != 1:
            raise ValueError("DLL must be a regular, non-hardlinked file")
        digest = hashlib.sha256(present.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError("unreviewed DLL checksum; refusing mutation")
        rows.append({"path": relative, "sha256": digest,
                     "state": "original" if original.exists() else "preserved"})
    return rows


def current_environment(expected):
    if (sys.platform != "win32" or sys.version_info[:2] != (3, 8)
            or sys.implementation.name != "cpython"):
        raise ValueError("requires Windows CPython 3.8")
    root = Path(sys.prefix).resolve()
    for candidate in (Path(sys.prefix).absolute(), *Path(sys.prefix).absolute().parents):
        if candidate.is_symlink() or getattr(candidate.lstat(), "st_file_attributes", 0) & 0x400:
            raise ValueError("environment ancestry must not contain reparse points")
    if root == Path(sys.base_prefix).resolve() or not (root / "pyvenv.cfg").is_file():
        raise ValueError("requires a dedicated virtual environment")
    settings = {}
    for line in (root / "pyvenv.cfg").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            settings[key.strip().lower()] = value.strip().lower()
    if settings.get("include-system-site-packages") != "false":
        raise ValueError("requires system site packages disabled")
    if not expected.is_absolute() or expected.resolve() != root:
        raise ValueError("expected environment must match this interpreter's venv")
    if root.lstat().st_file_attributes & 0x400:
        raise ValueError("environment root must not be a reparse point")
    return root


def probe_system_runtime():
    buffer = ctypes.create_unicode_buffer(32768)
    get_directory = ctypes.WinDLL("kernel32", use_last_error=True).GetSystemDirectoryW
    get_directory.argtypes = [ctypes.c_wchar_p, ctypes.c_uint]
    get_directory.restype = ctypes.c_uint
    length = get_directory(buffer, len(buffer))
    if not 0 < length < len(buffer):
        raise OSError("cannot locate system runtime directory")
    runtime = Path(buffer.value) / "msvcp140.dll"
    if not runtime.is_file():
        raise ValueError("system MSVCP140 runtime is absent; no installation performed")
    # Preload only the OS-provided absolute path, never a PATH/search-name DLL.
    code = (
        "import ctypes,sys; runtime=ctypes.WinDLL(sys.argv[1]); "
        "import pandas,pyarrow,onnx; print('DSNNML_SYSTEM_RUNTIME_OK')"
    )
    result = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(runtime)],
                            stdin=subprocess.DEVNULL, capture_output=True,
                            timeout=30, check=False)
    if result.returncode or result.stdout.strip() != b"DSNNML_SYSTEM_RUNTIME_OK":
        raise ValueError("system runtime import probe failed; environment unchanged")
    return {"path": str(runtime), "sha256": hashlib.sha256(runtime.read_bytes()).hexdigest()}


def change(root, restore=False):
    """Mutate only validated files; recover a partial operation with --restore.

    Windows rename refuses destination overwrite. An exclusive lock serializes
    this tool, not arbitrary installers; the operator must stop other writers.
    """
    lock = root / ".dsnnml-native-runtime.lock"
    with lock.open("x", encoding="ascii") as handle:
        handle.write(str(os.getpid()))
    try:
        rows = inspect(root)  # Validate both before the first rename.
        desired = "original" if restore else "preserved"
        for row in rows:
            if row["state"] == desired:
                continue
            # Recheck all states before each rename, including after partial work.
            inspect(root)
            original = owned_path(root, row["path"])
            backup = owned_path(root, row["path"] + SUFFIX)
            source, destination = (backup, original) if restore else (original, backup)
            if destination.exists():
                raise ValueError("destination already exists; refusing overwrite")
            source.rename(destination)
        return inspect(root)
    finally:
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-environment", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--apply", action="store_true")
    action.add_argument("--restore", action="store_true")
    args = parser.parse_args(argv)
    root = current_environment(args.expected_environment)
    rows = inspect(root)
    runtime = None
    if args.apply:
        runtime = probe_system_runtime()
    if args.apply or args.restore:
        rows = change(root, restore=args.restore)
    print(json.dumps({"environment": str(root), "files": rows,
                      "action": "apply" if args.apply else "restore" if args.restore else "preview",
                      "system_runtime_probe": runtime, "acceptance_verified": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
