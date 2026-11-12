import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.coverage_source import evaluate_coverage_source
from tests.service.test_sac_simulation import environment


def request(tmp_path, member):
    return dict(artifact=environment(tmp_path / "control.npz").to_dict(), member=member,
                columns=[0], row_start=0, row_stop=2,
                parameters=dict(bounds=[[-1, 1]], input_names=["position"], input_units=["1"], n_bins=4))


@pytest.mark.parametrize("member,expected", [("train_initial_states", 1),
                                             ("validation_initial_states", 0), ("test_initial_states", 0)])
def test_explicit_split_report_http(tmp_path, member, expected):
    value = request(tmp_path, member)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/coverage/sources/reports", json=value)
        assert response.status_code == 201, response.text
        report = client.get(response.json()["download_url"]).json()
        assert report["source"]["member"] == member
        assert report["source"]["source_shape"] == [2, 1]
        assert report["coverage"]["report"]["boundary_coverage"] == expected
        assert not report["training_split_verified"]
        assert "不是策略执行轨迹覆盖" in report["coverage"]["limitations_zh"][0]
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("member", [None, "A", "B", "conditions"])
def test_control_split_is_not_implicitly_selected(tmp_path, member):
    value = request(tmp_path, member)
    if member is None:
        value.pop("member")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.post("/coverage/sources/evaluate", json=value).status_code == 422


@pytest.mark.parametrize("failure", ["overlap", "unstable", "width", "range"])
def test_training_loader_contract_is_enforced_without_training(tmp_path, failure):
    value = request(tmp_path, "train_initial_states")
    path = tmp_path / "control.npz"
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    if failure == "overlap":
        arrays["test_initial_states"] = arrays["train_initial_states"].copy()
    elif failure == "unstable":
        arrays["A"][:] = 1.1
    elif failure == "width":
        arrays["B"] = np.zeros((2, 1))
    else:
        arrays["validation_initial_states"][:] = 3
    np.savez(path, **arrays)
    value["artifact"] = ArtifactRef.from_local_file("control", path, kind="dataset", format="npz",
                          metadata={"contract_id": "offline-control-v1"}).to_dict()
    with pytest.raises(ValueError):
        evaluate_coverage_source(**value)
