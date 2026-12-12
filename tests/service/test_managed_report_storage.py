"""Saved analysis reports must not bypass a changed maintenance boundary."""
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.eval.test_benchmark_report import case


@pytest.mark.parametrize("directory,url", [
    ("benchmark_reports", "/benchmark/reports/"),
    ("benchmark_source_reports", "/benchmark/sources/reports/"),
    ("coverage_reports", "/coverage/reports/"),
    ("coverage_run_reports", "/coverage/sac-runs/reports/"),
    ("coverage_lstm_reports", "/coverage/lstm-runs/reports/"),
    ("sensitivity_reports", "/sensitivity/reports/"),
    ("transition_reports", "/transitions/reports/"),
    ("transition_dataset_reports", "/transitions/datasets/reports/"),
])
def test_report_download_family_checks_storage_before_missing_file(tmp_path, directory, url):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        assert api.get(url + "0" * 64).status_code == 404
        target = jobs / directory
        target.mkdir()
        with (target / ".maintainer-store.json").open("x") as stream:
            stream.write('{"contract":"unverifiable-synthetic-storage"}')
        rejected = api.get(url + "0" * 64)
        assert rejected.status_code == 409, rejected.text
        assert "error" in rejected.json()
        assert api.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("operation", ["download", "save"])
def test_report_access_refuses_protected_directory(tmp_path, operation):
    jobs = tmp_path / "jobs"
    body = {"cases": [case()]}
    with TestClient(create_app(jobs_dir=jobs)) as api:
        saved = api.post("/benchmark/reports", json=body)
        assert saved.status_code == 201, saved.text
        receipt = saved.json()
        downloaded = api.get(receipt["download_url"])
        assert downloaded.status_code == 200, downloaded.text
        directory = jobs / "benchmark_reports"
        original = {p: p.read_bytes() for p in directory.iterdir()}
        with (directory / ".maintainer-store.json").open("x") as stream:
            stream.write('{"contract":"unverifiable-synthetic-storage"}')
        rejected = (api.get(receipt["download_url"]) if operation == "download"
                    else api.post("/benchmark/reports", json=body))
        assert rejected.status_code == 409, rejected.text
        expected = "BENCHMARK_REPORT_INVALID" if operation == "download" else "BENCHMARK_REPORT_WRITE_FAILED"
        assert rejected.json()["error"]["code"] == expected
        assert "report_id" not in rejected.json()
        assert api.get("/jobs").json()["jobs"] == []
    assert all(p.read_bytes() == value for p, value in original.items())


def test_boundary_changed_during_report_read_is_refused(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        saved = api.post("/benchmark/reports", json={"cases": [case()]})
        assert saved.status_code == 201, saved.text
        receipt = saved.json()
        target = jobs / "benchmark_reports" / (receipt["report_id"] + ".json")
        original = target.read_bytes()
        original_open = Path.open
        observed = []

        def observe(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if path == target and mode == "rb":
                observed.append(1)
                with original_open(target.parent / ".maintainer-store.json", "x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            return original_open(path, *args, **kwargs)

        with monkeypatch.context() as files:
            files.setattr(Path, "open", observe)
            response = api.get(receipt["download_url"])
        assert observed == [1]
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "BENCHMARK_REPORT_INVALID"
        assert "report_sha256" not in response.json()
    assert target.read_bytes() == original


def test_boundary_changed_during_publication_does_not_claim_success(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        body = {"cases": [case()]}
        expected = api.post("/benchmark/evaluate", json=body)
        assert expected.status_code == 200, expected.text
        identity = expected.json()["report_sha256"]
        target = jobs / "benchmark_reports" / (identity + ".json")
        original_replace = os.replace
        observed = []

        def publish(source, destination):
            if Path(destination) == target:
                observed.append(1)
                with (target.parent / ".maintainer-store.json").open("x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            return original_replace(source, destination)

        with monkeypatch.context() as files:
            files.setattr(os, "replace", publish)
            response = api.post("/benchmark/reports", json=body)
        assert observed == [1]
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "BENCHMARK_REPORT_WRITE_FAILED"
        assert "persisted" not in response.json()
        # The file operation occurred before the post-check. Keep its evidence;
        # a failed HTTP reply must not claim rollback or authorize deletion.
        assert target.is_file()
        assert api.get("/benchmark/reports/" + identity).status_code == 409
        assert api.get("/jobs").json()["jobs"] == []
