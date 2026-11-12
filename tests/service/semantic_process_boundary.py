"""OS-boundary fixtures for the real read-only semantic HTTP worker."""

import json
import subprocess
from pathlib import Path

MODULE = "dsnnml.service.cnn_temporal_semantics_process"


def worker_command(args):
    if MODULE in args:
        return list(args), None
    if any(str(arg).endswith("_linux_preview_guardian.py") for arg in args):
        path = Path(args[-2])
        spec = json.loads(path.read_text())
        if MODULE in spec["command"]:
            return spec["command"], path
    return None, None


def replace_launch(monkeypatch, replacement):
    original = subprocess.Popen

    def launch(args, **kwargs):
        command, spec_path = worker_command(args)
        if command is not None:
            changed = replacement(command)
            if spec_path is None:
                args = changed
            else:
                spec = json.loads(spec_path.read_text())
                spec["command"] = changed
                spec_path.write_text(json.dumps(spec))
        return original(args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)


def after_exit(process, callback):
    """Observe one completed OS process; support both poll and communicate."""
    called = []
    poll, communicate = process.poll, process.communicate

    def once():
        if not called:
            called.append(True)
            callback()

    def checked_poll(*args, **kwargs):
        status = poll(*args, **kwargs)
        if status is not None:
            once()
        return status

    def checked_communicate(*args, **kwargs):
        result = communicate(*args, **kwargs)
        once()
        return result

    process.poll, process.communicate = checked_poll, checked_communicate


def chain_command(command, root, hold=False):
    helper = str(Path(__file__).resolve())
    # Execute the actual semantic reader before creating any descendants.
    code = ("import os,pathlib,runpy,subprocess,sys,time\n"
            "sys.stdin.buffer.read()\n"
            f"sys.argv=[{MODULE!r},{command[-2]!r},{command[-1]!r}]\n"
            f"runpy.run_module({MODULE!r},run_name='__main__')\n"
            f"root=pathlib.Path({str(root)!r})\n"
            "(root/'worker.pid').write_text(str(os.getpid()))\n"
            f"subprocess.Popen([sys.executable,'-I','-S','-B',{helper!r},str(root),'1'],start_new_session=True)\n"
            "deadline=time.monotonic()+10\n"
            "while not (root/'3.pid').exists() and time.monotonic()<deadline: time.sleep(.01)\n"
            "assert (root/'3.pid').exists()\n")
    if hold:
        code += ("deadline=time.monotonic()+60\n"
                 "while not (root/'release').exists() and time.monotonic()<deadline: time.sleep(.01)\n")
    return [command[0], "-B", "-c", code]


if __name__ == "__main__":
    import os
    import sys
    import time

    root, level = Path(sys.argv[1]), int(sys.argv[2])
    (root / (str(level) + ".pid")).write_text(str(os.getpid()))
    if level < 3:
        subprocess.Popen([sys.executable, "-I", "-S", "-B", __file__, str(root), str(level + 1)],
                         start_new_session=True)
    deadline = time.monotonic() + 60
    while not (root / "release").exists() and time.monotonic() < deadline:
        time.sleep(.01)
