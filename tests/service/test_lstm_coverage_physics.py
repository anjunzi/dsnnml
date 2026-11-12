"""Actual CPU physics sources with mapped raw columns; each fit is two epochs."""

import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.analysis.temporal_coverage import window_row_coverage
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.test_lstm_custom_physics_api import request as custom_request
from tests.service.test_lstm_pinn_candidate_api import request as preset_request
from tests.service.test_lstm_snapshot_api import _submit


@pytest.mark.parametrize("factory", [preset_request, custom_request], ids=["preset", "custom"])
def test_physics_mapped_source_matches_actual_window_rows(tmp_path, factory):
    body = factory(tmp_path)
    path = tmp_path / "windows.parquet"
    original = pd.read_parquet(path)
    # Deliberately reorder the physical columns; API indices refer to model inputs.
    original.rename(columns={"T3": "sensor_temperature", "Wf": "sensor_flow", "T4": "target_temperature"})[
        ["target_temperature", "sensor_flow", "sensor_temperature"]
    ].to_parquet(path)
    network = next(n for n in body["recipe_snapshot"]["nodes"] if n["component"] == "LSTMBlackbox")
    network["parameters"]["variable_mapping"] = {
        "sensor_temperature": "T3", "sensor_flow": "Wf", "target_temperature": "T4"}
    assert network["parameters"]["epochs"] == 2
    artifact = ArtifactRef.from_local_file("mapped-physics", path, kind="dataset", format="parquet",
        metadata={"contract_id": "timeseries-supervised-v1"}).to_dict()
    body["data_bindings"]["network.training_data"] = artifact
    parameters = dict(bounds=[[0, 4], [80, 120]], input_names=["Wf", "T3"], input_units=["kg/s", "K"])
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        job, trained = _submit(client, body)
        for split in ("train", "validation", "test"):
            response = client.post(f"/coverage/lstm-runs/{job}/evaluate", json={
                "dataset_sha256": artifact["checksum"][7:], "split": split, "columns": [1, 0],
                "parameters": parameters})
            assert response.status_code == 200, response.text
            report = response.json()
            numerical = report["numerical"]
            assert numerical["input_variables"] == ["Wf", "T3"]
            selection = numerical["result"]["selection"]
            expected = window_row_coverage(torch.from_numpy(original[["Wf", "T3"]].to_numpy(dtype="float32")),
                seq_len=8, stride=2, ratios=selection["ratios"], split=split, parameters=parameters)
            assert numerical["result"] == expected
            assert report["window_dataset_binding_verified"]
            assert not report["optimizer_visits_verified"]
        assert len(client.get("/jobs").json()["jobs"]) == 1
        assert client.get(f"/jobs/{job}").json()["summary"] == trained["summary"]
