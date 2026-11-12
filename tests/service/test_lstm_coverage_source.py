import copy
import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.lstm_coverage_source import read_lstm_coverage_source
from dsnnml.service.sensitivity_source import _digest
from tests.service.test_lstm_designed_chain import request as designed_request
from tests.service.test_lstm_snapshot_api import _request, _submit


def training_request(tmp_path, family):
    body = (designed_request if family == "designed" else _request)(tmp_path)
    body["device"] = "cpu"
    artifact = ArtifactRef.from_local_file("trajectory", tmp_path / "windows.parquet", kind="dataset", format="parquet",
                                         metadata={"contract_id": "timeseries-supervised-v1"}).to_dict()
    body["data_bindings"]["network.training_data"] = artifact
    assert body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] == 2
    return body, artifact


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_actual_trained_source_authority_and_numerical_binding(tmp_path, family, monkeypatch):
    training, artifact = training_request(tmp_path, family)
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        job, trained = _submit(client, training)
        manager = app.state.manager
        order, snapshot, data, evidence = read_lstm_coverage_source(manager._orders, manager.jobs_dir, job)
        assert snapshot and data and order["order_id"] == evidence["order_id"]
        assert evidence["dataset_sha256"] == artifact["checksum"][7:]
        args = dict(dataset_sha256=evidence["dataset_sha256"], split="train", columns=[0],
                    parameters=dict(bounds=[[80, 120]], input_names=["speed"], input_units=["1"]))
        url = f"/coverage/lstm-runs/{job}"
        evaluated = client.post(url + "/evaluate", json=args)
        assert evaluated.status_code == 200, evaluated.text
        report = evaluated.json()
        assert report["window_dataset_binding_verified"] and not report["optimizer_visits_verified"]
        assert report["run_binding"] == evidence
        assert report["numerical"]["result"]["selection"]["window_count"] > 0
        assert report["report_sha256"] == _digest({k: v for k, v in report.items() if k != "report_sha256"})
        saved = client.post(url + "/reports", json=args)
        assert saved.status_code == 201, saved.text
        receipt = saved.json()
        assert receipt["report_id"] == report["report_sha256"]
        assert client.get(receipt["download_url"]).json() == report
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        for name in ("LSTMRunCoverageRequest", "WindowRowSelection", "WindowCoverageResult", "WindowFingerprint",
                     "LSTMNumericalReport", "LSTMRunBinding", "LSTMRunCoverageResponse"):
            assert all(prop.get("description") for prop in schemas[name]["properties"].values())
        assert len(client.get("/jobs").json()["jobs"]) == 1
        assert client.get(f"/jobs/{job}").json()["summary"] == trained["summary"]
        from dsnnml.service import lstm_coverage_source

        numerical = copy.deepcopy(report["numerical"])
        def change_stage(*args):
            path = next((manager.jobs_dir / job / "stages").glob("*.json"))
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["execution_fingerprint"] = "0" * 64
            path.write_text(json.dumps(manifest), encoding="utf-8")
            return numerical
        with monkeypatch.context() as patch:
            patch.setattr(lstm_coverage_source, "inspect_isolated", change_stage)
            assert client.post(url + "/evaluate", json=args).status_code == 409
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.get(receipt["download_url"]).json() == report
        assert client.post(url + "/evaluate", json=args).status_code == 409
        target = tmp_path / "jobs" / "coverage_lstm_reports" / (receipt["report_id"] + ".json")
        target.write_text("{}")
        assert client.get(receipt["download_url"]).status_code == 409


def test_missing_and_unsafe_identity_refused(tmp_path):
    class Repository:
        def get_run_with_order(self, job):
            return None
    for job in ("missing", "../other", "", None):
        with pytest.raises(ValueError):
            read_lstm_coverage_source(Repository(), tmp_path, job)
