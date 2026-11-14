"""No Linux submission is opened by private lifecycle development."""
import sys

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_tpe_admission import prepared
from tests.service.test_cnn_progress_inspection import _files

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux public runtime gate")


def test_operator_flag_does_not_bypass_unqualified_linux_submission(tmp_path):
    order, _, root = prepared(tmp_path)
    before = _files(root)
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_submission_enabled=True, tpe_data_roots=[tmp_path])
    with TestClient(app) as client:
        for _ in range(2):
            response = client.post("/cnn/tpe/orders", json={**order, "idempotency_key": "linux-not-open"})
            assert response.status_code == 503, response.text
            assert response.json()["error"]["code"] == "TPE_RUNTIME_UNAVAILABLE"
        assert not app.state.manager._orders.list_runs()
        assert not app.state.manager._futures
    assert _files(root) == before
