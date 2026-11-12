"""Report only the evidence checked by each recovery path."""

import pytest

from dsnnml.service.retry_validation import retry_admission_report


@pytest.mark.parametrize("parallel", [False, True])
def test_parallel_report_does_not_claim_serial_commit_window(parallel):
    checks = {"hpo_supervised_files": True, "hpo_numerical": True, "hpo_parallel": parallel}
    result = retry_admission_report("source", lambda: ({"job_id": "child", "device": "cpu"}, False, {}),
        checks=checks)
    assert result["eligible"]
    assert ("checkpoint_commit_window" in result["checked"]) is (not parallel)
    assert ("parallel_journal_checkpoint_binding" in result["checked"]) is parallel
    assert "actual_recovery" in result["pending_checks"]
    assert result["checkpoint_eligibility"] == "not_fully_evaluated"
