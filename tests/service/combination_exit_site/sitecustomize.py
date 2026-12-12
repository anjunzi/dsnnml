"""Opt-in filesystem fault for fixture-owned service subprocesses only.

Not imported by application code. The test adds this directory only to its
child environment, so spawned production workers use the same bounded gate.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _install():
    root_value = os.environ.get("DSNNML_TEST_EXIT_GATE_ROOT")
    jobs_value = os.environ.get("DSNNML_TEST_EXIT_GATE_JOBS")
    epoch_value = os.environ.get("DSNNML_TEST_EXIT_GATE_EPOCH")
    if not root_value or not jobs_value or not epoch_value:
        return
    root, jobs, epoch = Path(root_value).resolve(), Path(jobs_value).resolve(), int(epoch_value)
    batches = int(os.environ.get("DSNNML_TEST_EXIT_GATE_BATCHES", "0"))
    original = os.replace

    def replace(source, destination, *args, **kwargs):
        result = original(source, destination, *args, **kwargs)
        path = Path(destination).resolve()
        run = None
        if path.parent.name == "cnn_temporal_training":
            run = path.parent.parent
        elif path.parent.name in {"in_progress", "field_candidate_in_progress"} and path.parent.parent.name == "checkpoints":
            run = path.parent.parent.parent
        if run is not None and run.parent == jobs and path.name.endswith("-resume.json"):
            manifest = json.loads(path.read_text("utf-8"))
            if (manifest["completed_epoch"], manifest.get("completed_batches", 0)) == (epoch, batches):
                if os.environ.get("DSNNML_TEST_EXIT_DESCENDANTS") == "2":
                    subprocess.Popen([sys.executable, "-S", "-B",
                                      str(Path(__file__).with_name("descendant.py")), str(root), "2"],
                                     start_new_session=os.environ.get("DSNNML_TEST_EXIT_DESCENDANT_SESSION") != "inherited",
                                     close_fds=True)
                    descendant_deadline = time.monotonic() + 5
                    while not all((root / f"descendant-{i}.json").exists() for i in (1, 2)):
                        if time.monotonic() >= descendant_deadline:
                            raise OSError("owned descendant fixture did not start")
                        time.sleep(.02)
                with (root / "node.pending").open("x") as stream:
                    json.dump(dict(pid=os.getpid(), parent=os.getppid(), run_id=run.name), stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                original(root / "node.pending", root / "node.json")
                deadline = time.monotonic() + 25
                while not (root / "release-node").exists() and time.monotonic() < deadline:
                    time.sleep(.05)
                raise OSError("owned combination gate released; never train past service exit")
        return result

    os.replace = replace


_install()
