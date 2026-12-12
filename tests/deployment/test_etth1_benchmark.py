import hashlib
import json
import sys

import pandas as pd
import pytest

from scripts.prepare_etth1_benchmark import prepare


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "ETTh1.csv"
    dates = pd.date_range("2020-01-01", periods=243, freq="h")
    frame = pd.DataFrame({"date": dates, **{k: range(243) for k in ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")}})
    frame.to_csv(path, index=False)
    return path


def build(source, output):
    return prepare(source, output, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())


def test_etth1_aligns_within_each_split_and_scores_the_same_holdout_rows(source, tmp_path):
    output = tmp_path / "benchmark"
    build(source, output)
    data = pd.read_parquet(output / "etth1.parquet")
    assert len(data) == 240
    for i, expected in {0: (0, 1), 167: (167, 168), 168: (169, 170), 204: (206, 207)}.items():
        assert tuple(data.loc[i, ["OT", "OT_next"]]) == expected
    manifest = json.loads((output / "benchmark_manifest.json").read_bytes())
    assert manifest["persistence_holdout"] == {"rows": 24, "mae": 1.0, "rmse": 1.0}
    request = json.loads((output / "production_order.local.json").read_bytes())
    binding = request["data_bindings"]["network.training_data"]
    assert binding["checksum"] == "sha256:" + hashlib.sha256((output / "etth1.parquet").read_bytes()).hexdigest()
    assert request["initialization_policy"] == "fresh"


@pytest.mark.parametrize("damage", ["hash", "gap", "nan", "unsorted"])
def test_invalid_etth1_input_never_creates_benchmark(source, tmp_path, damage):
    frame = pd.read_csv(source)
    if damage == "gap":
        frame = frame.drop(index=20)
    elif damage == "nan":
        frame.loc[1, "OT"] = "NaN"
    elif damage == "unsorted":
        frame = frame.iloc[::-1]
    frame.to_csv(source, index=False)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        if damage == "hash":
            prepare(source, output, source_sha256="0" * 64)
        else:
            build(source, output)
    assert not output.exists()


def test_selection_bundle_physically_excludes_original_holdout(source, tmp_path):
    columns = pd.read_csv(source).columns[1:]
    pd.DataFrame({"date": pd.date_range("2020-01-01", periods=1203, freq="h"),
                  **{column: range(1203) for column in columns}}).to_csv(source, index=False)
    output = tmp_path / "selection"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    prepare(source, output, source_sha256=digest, selection_only=True)
    frame = pd.read_parquet(output / "etth1.parquet")
    assert frame["OT_next"].max() == 1021
    assert tuple(frame.loc[840, ["OT", "OT_next"]]) == (841, 842)
    assert tuple(frame.loc[983, ["OT", "OT_next"]]) == (985, 986)
    manifest = json.loads((output / "benchmark_manifest.json").read_bytes())
    assert manifest["source_rows_available_to_orders"] == 1022
    assert "persistence_holdout" not in manifest and "holdout" not in manifest["splits"]
    assert manifest["persistence_validation"] == {"rows": 120, "mae": 1.0, "rmse": 1.0}
    order = json.loads((output / "production_order.local.json").read_bytes())
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    assert int(len(frame) * params["train_ratio"]) == 840
    assert int(len(frame) * params["val_ratio"]) == 143


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CPU preflight; WIN01 unchanged")
def test_etth1_order_accepted_by_production_preflight(source, tmp_path):
    import onnx  # noqa: F401 -- qualified native initialization order
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app

    output = tmp_path / "benchmark"
    build(source, output)
    request = json.loads((output / "production_order.local.json").read_bytes())
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        result = api.post("/production-orders/validate", json=request)
        assert result.status_code == 200 and result.json()["submission_ready"], result.text
        assert api.get("/jobs").json()["jobs"] == []
