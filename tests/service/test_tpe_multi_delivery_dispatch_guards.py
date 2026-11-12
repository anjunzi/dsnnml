"""No process launch: vector retry admission rejects stale/foreign contracts."""

import pytest

from dsnnml.service import tpe_multi_delivery_dispatch as dispatch
from dsnnml.service.tpe_delivery_dispatch import _retry as scalar_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_recovery_reservation import _prepared


@pytest.mark.parametrize("fault", ["scalar", "status", "order", "source", "device", "contract"])
def test_vector_retry_preflight_does_not_write_on_rejection(tmp_path, monkeypatch, fault):
    repo, child = _prepared(tmp_path, monkeypatch)
    root = tmp_path / child
    if fault == "order":
        (root / "order.json").write_text("{}")
    elif fault != "scalar":
        field, value = {"status": ("status", "failed"), "source": ("source_job_id", ""),
                        "device": ("device", "cuda"), "contract": ("internal_execution_contract", "foreign")}[fault]
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run(child), field: value})
    before = _files(root), repo.get_run(child)
    with pytest.raises(ValueError):
        (scalar_retry if fault == "scalar" else dispatch._retry)(repo, tmp_path, child)
    assert (_files(root), repo.get_run(child)) == before
