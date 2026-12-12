"""Bounded synthetic descendant; no DSNNML imports, credentials, or task writes."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    root, level = Path(sys.argv[1]), int(sys.argv[2])
    if level not in (1, 2) or not root.is_dir():
        raise ValueError("only the owned two-level fixture is supported")
    child = None
    if level > 1:
        child = subprocess.Popen([sys.executable, "-S", "-B", __file__, str(root), str(level - 1)],
                                 start_new_session=os.environ.get("DSNNML_TEST_EXIT_DESCENDANT_SESSION") != "inherited",
                                 close_fds=True)
    marker = root / f"descendant-{level}.json"
    pending = marker.with_suffix(".pending")
    pending.write_text(json.dumps(dict(pid=os.getpid(), parent=os.getppid(), level=level)))
    os.replace(pending, marker)
    deadline = time.monotonic() + 25
    try:
        while not (root / "release-descendants").exists() and time.monotonic() < deadline:
            time.sleep(.02)
    finally:
        if child is not None:
            child.wait(timeout=5)


if __name__ == "__main__":
    main()
