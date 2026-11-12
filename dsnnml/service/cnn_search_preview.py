"""Single-slot, timed numerical preview; not an OS sandbox or resource promise."""

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from dsnnml.service.cnn_search_exit_authority import inspect_hpo_recovery_files
from dsnnml.service.cnn_search_exit_evidence import _object, _read

_SLOT = threading.BoundedSemaphore(1)
TIMEOUT_SECONDS = 45


def preview_hpo_numerical(repository, jobs_root, job_id, expected, *, parallel=False):
    if not _SLOT.acquire(blocking=False):
        raise ValueError("HPO numerical preview is busy")
    try:
        request = json.dumps(dict(jobs_root=str(Path(jobs_root).absolute()), job_id=job_id,
                                  expected=expected, parallel=parallel), allow_nan=False).encode("utf-8")
        if len(request) > 8 * 1024 * 1024:
            raise ValueError("oversized HPO numerical preview request")
        with tempfile.TemporaryDirectory(prefix="dsnnml-hpo-preview-") as directory:
            output = Path(directory) / "report.json"
            completed = subprocess.run([sys.executable, "-m", "dsnnml.service.cnn_search_numerical", str(output)],
                input=request, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=TIMEOUT_SECONDS,
                check=False, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if completed.returncode != 0:
                raise ValueError("HPO numerical source is incompatible or invalid")
            result = json.loads(_read(output, 64 * 1024), object_pairs_hook=_object)
        if parallel:
            from dsnnml.service.cnn_search_numerical import parallel_observation

            observed = parallel_observation(repository, jobs_root, job_id)[1]
            digest = expected["plan"]["source_journal_sha256"]
        else:
            observed = inspect_hpo_recovery_files(repository, jobs_root, job_id)
            digest = expected["journal_sha256"]
        if (result.get("source_job_id") != job_id or result.get("numerical_status") != "verified"
                or result.get("search_identity_status") != "verified" or result.get("recovery_authorized") is not False
                or result.get("journal_sha256") != digest or observed != expected):
            raise ValueError("HPO source changed during isolated preview")
        return result
    except subprocess.TimeoutExpired as exc:
        raise ValueError("HPO numerical preview timed out") from exc
    finally:
        _SLOT.release()
