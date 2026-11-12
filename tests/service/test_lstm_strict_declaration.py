"""Graph declarations describe policy, never a particular Run's eligibility."""
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_lstm_designed_chain import request as designed_request
from tests.service.test_lstm_snapshot_api import _request


@pytest.mark.parametrize("factory", [_request, designed_request], ids=["preset", "designed"])
def test_lstm_epoch_declaration_explains_strict_retry_without_starting_run(tmp_path, factory):
    graph = factory(tmp_path)["recipe_snapshot"]

    def prohibit_run(context):
        raise AssertionError("declaration must not start training")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=prohibit_run)) as client:
        response = client.post("/model-graphs/validate", json={"graph": graph})
        assert response.status_code == 200, response.text
        recovery = response.json()["training_capabilities"]["recovery"]
        assert recovery["checkpoint_eligibility"] == "not_evaluated"
        node = recovery["nodes"][0]
        assert node["granularities"] == ["completed_epoch"]
        assert node["internal_progress_status"] == "conditional"
        for text in ("显式失败retry", "直接来源", "缺失", "损坏", "身份/数据不符拒绝",
                     "不检索其它订单进度", "不从头回退", "fresh/retrain", "新建普通订单"):
            assert text in node["description_zh"]
        assert client.get("/jobs").json()["jobs"] == []
