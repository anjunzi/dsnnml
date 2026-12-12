"""OS-held dispatcher ownership; never infer liveness from a leftover file."""

import os
from pathlib import Path


class AnalysisStateUnavailable(Exception):
    """State access is not admitted; never bypass this to settle a task."""


def require_analysis_access(path, access_guard=None):
    from dsnnml.inference.storage_scope import require_independent_path

    try:
        (access_guard or require_independent_path)(path)
    except (OSError, ValueError, RuntimeError) as exc:
        raise AnalysisStateUnavailable("analysis state access unavailable") from exc


class AnalysisOwnerLock:
    def __init__(self, path, *, access_guard=None):
        path = Path(path).absolute()
        if path.resolve() != path:
            raise ValueError("analysis owner path must not redirect")
        require_analysis_access(path, access_guard)
        path.parent.mkdir(parents=True, exist_ok=True)
        require_analysis_access(path, access_guard)
        self.stream = path.open("a+b")
        try:
            require_analysis_access(path, access_guard)
            if path.stat().st_size == 0:
                self.stream.write(b"0")
                self.stream.flush()
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            require_analysis_access(path, access_guard)
        except BaseException:
            self.stream.close()
            raise

    def close(self):
        if self.stream.closed:
            return
        self.stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()
