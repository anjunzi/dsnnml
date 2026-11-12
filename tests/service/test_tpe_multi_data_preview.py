"""Vector-contract observation must not acquire training authority."""

import os

import pytest

from dsnnml.service import tpe_data_preview as preview
from dsnnml.service.job_manager import JobManager
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_supervision import prepared
from tests.training.test_tpe_multi_objective_replay import specification


@pytest.mark.parametrize("modes", [
    {"_multi": True, "_seeded": True}, {"_multi": 1}, {"_seeded": 1},
])
def test_preview_rejects_ambiguous_mode_before_observation(modes):
    with pytest.raises(ValueError, match="exclusive booleans"):
        preview.inspect_isolated(None, {}, **modes)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned preview")
@pytest.mark.parametrize("fault", [None, "data", "roots", "old_contract"])
def test_owned_vector_data_observation_has_no_admission(tmp_path, fault):
    manager = JobManager(tmp_path)
    try:
        order, _, root = prepared(tmp_path)
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
            specification()["multi_objective"])
        if fault == "data":
            (tmp_path / "data.npz").write_bytes(b"invalid archive")
        before = _files(root)
        options = {"_multi": fault != "old_contract"}
        if fault == "roots":
            allowed = tmp_path / "unrelated"
            allowed.mkdir()
            options["allowed_roots"] = [str(allowed)]
        if fault:
            with pytest.raises(ValueError):
                preview.inspect_isolated(manager, order, **options)
        else:
            report = preview.inspect_isolated(manager, order, **options)
            assert report["contract"] == MULTI_CONTRACT
            assert report["data_validation"] == "observed_valid"
            assert report["process_observation"]["tree"]["active_processes"] == 0
            assert not report["dispatch_authorized"]
            assert not report["persistent_state_modified"]
            assert report["write_scope"] == "temporary_report_only"
        assert _files(root) == before
        assert not manager._orders.list_runs()
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()
