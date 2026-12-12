"""Verify the fault targets POD even when enumeration yields LSTM first."""

import json
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest

from dsnnml.service import order_repository
from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service import test_s3_temporal_lineage as lineage

CASES = (
    lineage.test_stopped_ordinary_source_still_rejects_missing_direct_pod,
    lineage.test_final_source_observation_recheck_rejects_late_manifest_change,
    lineage.test_queued_source_manifest_change_is_refused_before_dispatch,
)


@pytest.mark.parametrize("case", CASES, ids=["missing_pod", "late_pod", "queued_pod"])
def test_fault_selects_pod_not_first_json(tmp_path, monkeypatch, case):
    # Stand-ins exercise only fixture targeting; no trusted Run or receipt.
    jobs = tmp_path / "jobs"
    stages = jobs / "source/stages"
    stages.mkdir(parents=True)
    pod, network = stages / "pod.json", stages / "network.json"
    pod.write_text(json.dumps({"node_id": "pod", "component": "PODReducer"}), encoding="utf-8")
    network.write_text(json.dumps({"node_id": "network", "component": "LSTMBlackbox"}), encoding="utf-8")
    before = {p: p.read_bytes() for p in (pod, network)}
    order = {"order_id": "synthetic"}
    original_glob = Path.glob

    def network_first(path, pattern):
        if path == stages and pattern == "*.json":
            return iter([network, pod])
        return original_glob(path, pattern)

    def reject_only_expected_pod_change():
        assert network.read_bytes() == before[network], "fault changed LSTM instead of POD"
        if case is CASES[0]:
            assert not pod.exists(), "POD removal was not exercised"
        else:
            assert pod.read_bytes() == before[pod] + b" ", "POD manifest change was not exercised"
        raise RecoveryStopUnverifiedError("synthetic expected POD fault")

    def prepare(*args):
        if case is CASES[0]:
            reject_only_expected_pod_change()
        return {"records": [{}], "ordinary_recovery": {"temporal_pod_stages": [{}], "temporal_training": [{}]},
                "recheck": reject_only_expected_pod_change}

    class Repository:
        def __init__(self, root):
            self.pending = None

        def reserve_retry(self, **kwargs):
            self.pending = kwargs["initial_run"]
            return self.pending, False

        def get_run(self, job_id):
            assert job_id == "pending-child"
            return self.pending

    monkeypatch.setattr(Path, "glob", network_first)
    monkeypatch.setattr(lineage, "completed", lambda *a, **kw: (order, jobs, []))
    monkeypatch.setattr(order_repository, "ProductionOrderRepository", Repository)
    monkeypatch.setattr(authority, "prepare_recovery", prepare)
    monkeypatch.setattr(authority, "require_dispatch", lambda *a: reject_only_expected_pod_change())
    case(tmp_path)
    assert network.read_bytes() == before[network]
