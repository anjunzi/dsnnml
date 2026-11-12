"""Format-only negative gates: these fixtures never prove numerical recovery."""

import pytest

from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_delivery_import_failure import close_delivery_import_failure
from dsnnml.service.tpe_seed_delivery_source import RECOVERY_FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_authority import owned


@pytest.mark.parametrize("fault,match", [
    ("cancellation", "time or error"), ("uncommitted", "committed training-free"),
    ("receipt_mismatch", "receipt or ancestry"),
])
def test_unsafe_import_outcomes_cannot_close_or_replace_evidence(tmp_path, fault, match):
    repository = owned(tmp_path)
    original = repository.get_run("child")
    claim = dict(version="seeded-tpe-delivery-recovery-v1", phase="preparing", run_id="child",
                 source_run_id="run", training_performed=False, recovery_authorized=False)
    with repository._connect() as connection:
        repository._upsert_run(connection, {**original, RECOVERY_FIELD: claim})
    authorities = capture_seeded_retry_chain(repository, tmp_path, "run", "child")
    terminal = {**claim, "phase": "import_failed", "preparation_elapsed_seconds": 1.,
                "error_type": "CancellationRequested" if fault == "cancellation" else "OSError"}
    with repository._connect() as connection:
        repository._upsert_run(connection, {**original, RECOVERY_FIELD: claim if fault == "uncommitted" else terminal})
    receipt = dict(authorities=authorities, terminal=terminal if fault != "receipt_mismatch" else {})
    (tmp_path / "child/seeded-tpe-delivery-recovery.json").write_bytes(_bytes(receipt))
    before = repository.get_run_with_order("child"), _files(tmp_path / "child")
    with pytest.raises(ValueError, match=match):
        close_delivery_import_failure(repository, tmp_path, "child", error="injected import failure")
    assert (repository.get_run_with_order("child"), _files(tmp_path / "child")) == before
    assert not (tmp_path / "child/seeded-tpe-delivery-import-failure-completion").exists()
