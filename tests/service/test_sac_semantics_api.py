"""HTTP data validation only; optional declaration is never silently ignored."""

from copy import deepcopy
from types import SimpleNamespace

import onnx  # noqa: F401 -- native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_sac_semantics import declaration
from tests.service.test_sac_simulation import environment


def test_optional_semantics_validation_and_bad_count(tmp_path, monkeypatch):
    from dsnnml.training import sac_offline

    def forbidden(*a, **k):
        raise AssertionError("data validation cannot train or dispatch")

    monkeypatch.setattr(sac_offline, "fit_sac", forbidden)
    app = create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)
    artifact = environment(tmp_path / "environment.npz").to_dict()
    with TestClient(app) as client:
        original = client.post("/datasets/validate", json=dict(contract_id="offline-control-v1", artifact=artifact)).json()
        assert original["valid"]
        raw = declaration()
        raw["state_variables"] = raw["state_variables"][:1]
        artifact["metadata"]["control_semantics"] = raw
        valid = client.post("/datasets/validate", json=dict(contract_id="offline-control-v1", artifact=artifact)).json()
        assert valid["valid"], valid
        assert valid["observed"]["control_semantics"]["definition"] == raw
        for bad in (None, declaration()):
            invalid = deepcopy(artifact)
            invalid["metadata"]["control_semantics"] = bad
            result = client.post("/datasets/validate", json=dict(contract_id="offline-control-v1", artifact=invalid)).json()
            assert not result["valid"], result
            assert "DATASET_CONTROL_SEMANTICS_INVALID" in str(result)
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("bad", [None, declaration()])
def test_executor_rechecks_semantics_before_any_fit(tmp_path, monkeypatch, bad):
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.sac_execution import execute_sac
    from dsnnml.training import sac_offline

    artifact = environment(tmp_path / "environment.npz").to_dict()
    artifact["metadata"]["control_semantics"] = bad
    monkeypatch.setattr(sac_offline, "fit_sac", lambda *a, **k: pytest.fail("invalid metadata cannot train"))
    context = SimpleNamespace(component="SACAgent", runtime=object(), cancellation_token=None,
                              inputs={"environment": ArtifactRef.from_value(artifact)})
    with pytest.raises(ValueError):
        execute_sac(context)
