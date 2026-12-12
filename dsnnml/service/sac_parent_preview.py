"""Internal timed SAC parent preview; no public admission or training."""

import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.sac_parent_authority import inspect_sac_parent_files

_SLOT = threading.BoundedSemaphore(1)
TIMEOUT_SECONDS = 45


def sac_parent_preview(repository, jobs_root, job_id, *, candidate_request=None, read_guard=None):
    """Authority-bracketed numerical observation, never a reusable permit.

    Process isolation/time/byte budgets are not an OS sandbox or hard RSS cap.
    HTTP exposes observations only; submission must repeat authoritative checks.
    """
    if not _SLOT.acquire(blocking=False):
        raise CandidateParentError("SAC_PARENT_PREVIEW_BUSY", "已有SAC父模型预检运行，请稍后重试。", 409)
    try:
        record = repository.get_run_with_order(job_id)
        observation = inspect_sac_parent_files(repository, jobs_root, job_id, read_guard=read_guard)
        guarded_environments = []
        if read_guard is not None:
            from dsnnml.domain.artifacts import ArtifactRef

            # Check source environment before a separate numerical process can
            # open it. The callback is trusted service context, never HTTP data.
            for binding in record["order"]["data_bindings"].values():
                local = ArtifactRef.from_value(binding).local_uri_path()
                if local is not None:
                    read_guard(local)
                    guarded_environments.append(local)
        if candidate_request is not None:
            from dsnnml.domain.sac_candidate_request import resolve_sac_candidate_request
            from dsnnml.service.sac_candidate_parent_contract import parent_training_parameters

            resolve_sac_candidate_request(candidate_request, parent_training_parameters(record["order"]))
            if read_guard is not None:
                local = ArtifactRef.from_value(candidate_request["environment"]).local_uri_path()
                if local is not None:
                    read_guard(local)
                    guarded_environments.append(local)
        request = json.dumps({"root": str(Path(jobs_root).absolute() / job_id),
                              "order": record["order"], "observation": observation,
                              "candidate_request": candidate_request}, allow_nan=False).encode("utf-8")
        if len(request) > 8 * 1024 * 1024:
            raise ValueError("oversized SAC preview request")
        with tempfile.TemporaryDirectory(prefix="dsnnml-sac-parent-") as directory:
            output = Path(directory) / "report.json"
            completed = subprocess.run([sys.executable, "-m", "dsnnml.service.sac_parent_numerical", str(output)],
                input=request, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=TIMEOUT_SECONDS,
                check=False, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
            if completed.returncode != 0:
                raise ValueError("SAC numerical worker failed")
            with output.open("rb") as stream:
                raw = stream.read(64 * 1024 + 1)
            if len(raw) > 64 * 1024:
                raise ValueError("oversized SAC preview result")
            result = json.loads(raw)
        for local in guarded_environments:
            read_guard(local)
        if (result.get("parent_job_id") != job_id or result.get("numerical_status") != "verified"
                or result.get("submission_status") != "not_available"
                or result.get("control_semantics_sha256") != observation["control_semantics_sha256"]
                or inspect_sac_parent_files(repository, jobs_root, job_id, read_guard=read_guard) != observation
                or repository.get_run_with_order(job_id) != record):
            raise ValueError("SAC parent changed during numerical preview")
        if candidate_request is not None:
            candidate = result.get("candidate", {})
            if (candidate.get("data_status") != "verified" or candidate.get("submission_status") != "not_available"
                    or "sha256:" + candidate.get("candidate_environment_sha256", "")
                    != candidate_request["environment"]["checksum"]):
                raise ValueError("incomplete SAC candidate data result")
        return {**observation, **result}
    except CandidateParentError:
        raise
    except (ValueError, TypeError, KeyError, OSError, subprocess.TimeoutExpired) as exc:
        code = "SAC_CANDIDATE_PREVIEW_INVALID" if candidate_request is not None else "SAC_PARENT_NUMERICAL_INVALID"
        raise CandidateParentError(code,
            "SAC父模型或候选参数/环境预检未通过、超时或父记录变化；未开放候选提交。", 409) from exc
    finally:
        _SLOT.release()
