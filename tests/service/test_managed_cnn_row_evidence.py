"""Real CNN paired evaluation rechecks optional training-row evidence paths."""
import hashlib
import json
import os
import shutil
from multiprocessing.process import BaseProcess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_cnn_ewc_lifecycle import setup as cnn_inputs
from tests.service.test_lstm_snapshot_api import _submit
from tests.service.test_managed_candidate_inputs import _separate_inputs


def _declarations(role, path):
    with np.load(path) as data:
        return {"contract_id": "cnn-sample-provenance-v1", "namespace": "synthetic-row-guard",
            "splits": {split: {"sample_ids": [role + split + str(i) for i in range(len(data[split + "_grids"]))],
                               "group_ids": [role + split] * len(data[split + "_grids"])}
                       for split in ("train", "validation", "test")}}


@pytest.mark.parametrize("protected_after", [None, "retention_data", "adaptation_data"])
def test_cnn_optional_training_row_protection_is_rechecked(tmp_path, monkeypatch, protected_after):
    training_request, body, _ = cnn_inputs(tmp_path)
    body.pop("cnn_ewc")
    body["epochs"] = 1
    paths = _separate_inputs(tmp_path, body)
    directory = tmp_path / "candidate_training"
    directory.mkdir()
    paths["training"] = directory / "data.npz"
    shutil.copyfile(ArtifactRef.from_value(body["artifact"]).local_uri_path(), paths["training"])
    body["artifact"]["uri"] = paths["training"].as_uri()
    for role, ref in {"training": body["artifact"], **body["assessment"]}.items():
        ref.setdefault("metadata", {})["sample_provenance"] = _declarations(role, paths[role])
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()}
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, training_request)
    before.update({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (jobs / parent).rglob("*") if p.is_file()})
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if protected_after and not armed:
            workspace, = [p for p in jobs.iterdir() if p.is_dir() and p.name != parent and (p / "order.json").is_file()]
            with (tmp_path / "cnn-row-fault.json").open("x") as stream:
                json.dump(dict(workspace=str(workspace), training=str(paths["training"]),
                               trigger=str(paths[protected_after])), stream)
            armed.append(workspace)
            with monkeypatch.context() as environment:
                environment.setenv("DSNNML_TEST_CNN_ROW_ROOT", str(tmp_path))
                environment.setenv("PYTHONPATH", str(Path(__file__).parent / "cnn_row_read_site")
                                   + os.pathsep + os.environ.get("PYTHONPATH", ""))
                return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{parent}/candidates", json=body)
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert len([e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]) == 1
            if protected_after:
                assert armed == [jobs / child]
                observed = json.loads((tmp_path / "cnn-row-observed.json").read_text())
                assert observed["training"] == str(paths["training"])
                assert observed["trigger"] == str(paths[protected_after])
                assert observed["training_read_closes"] >= 2
                assert jobs / child in Path(observed["model"]).parents
                audit = tmp_path / "protected-file-opens.jsonl"
                assert not audit.exists(), audit.read_text() if audit.exists() else ""
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert api.get(f"/jobs/{child}/model").status_code != 200
                progress = jobs / child / "checkpoints/in_progress"
                assert any(progress.glob("*-resume.json")) and any(progress.glob("*.pt"))
            else:
                assert done["status"] == "succeeded", done
                report = done["summary"]["candidate_assessment"]
                assert report["sample_separation"]["status"] == "declared_ids_disjoint"
                assert report["sample_separation"]["source_independence_verified"] is False
                assert report["used_for_training_or_selection"] is False
                assert api.get(f"/jobs/{child}/model").status_code == 200
                assert api.get(f"/jobs/{child}/card").json()["evaluation"]["candidate_assessment"] == report
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in before.items())
