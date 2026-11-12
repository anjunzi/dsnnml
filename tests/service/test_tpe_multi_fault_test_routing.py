"""Test-harness regression: global patch cleanup must not erase fault selection."""

from types import SimpleNamespace

import pytest

from tests.service import test_tpe_multi_supervised_training as chain


@pytest.mark.parametrize("publication", [False, True])
@pytest.mark.parametrize("mode", ["failed", "canceled", "interrupted", "uncommitted"])
def test_fault_selection_is_explicit_after_patch_cleanup(tmp_path, monkeypatch, publication, mode):
    class FaultReached(Exception):
        pass

    def main(root, patches, failure, delivery_fault, **kwargs):
        patches.undo()
        expected = "recovery_publication_fault" if publication else "recovery_fault"
        assert kwargs == {expected: mode}
        assert not failure and delivery_fault == "export_failure"
        raise FaultReached
    monkeypatch.setattr(chain, "test_actual_vector_candidates_stop_then_readonly_final_verification", main)
    test = chain.test_actual_multi_recovery_publication_failures if publication else chain.test_actual_multi_recovery_export_failures
    with pytest.raises(FaultReached):
        test(tmp_path, monkeypatch, mode)


@pytest.mark.parametrize("publication", [False, True])
def test_successful_fallback_cannot_count_as_fault_coverage(tmp_path, monkeypatch, publication):
    (tmp_path / "retry-example").mkdir()
    monkeypatch.setattr(chain, "ProductionOrderRepository",
                        lambda root: SimpleNamespace(get_run=lambda key: {"status": "succeeded"}))
    with pytest.raises(AssertionError):
        chain._assert_recovery_fault_observed(tmp_path, "failed", publication=publication)


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode", ["failed", "canceled", "interrupted"])
def test_preparation_fault_selection_survives_cleanup(tmp_path, monkeypatch, stage, mode):
    from tests.service import test_tpe_multi_preparation_cpu as preparation

    class FaultReached(Exception):
        pass

    def main(root, patches, failure, delivery_fault, **kwargs):
        patches.undo()
        assert kwargs == {"preparation_fault": (stage, mode)}
        assert not failure and delivery_fault == "export_failure"
        raise FaultReached

    monkeypatch.setattr(chain, "test_actual_vector_candidates_stop_then_readonly_final_verification", main)
    with pytest.raises(FaultReached):
        preparation.test_actual_vector_preparation_failure_closes(tmp_path, monkeypatch, stage, mode)


def test_preparation_successful_fallback_is_not_fault_coverage(tmp_path, monkeypatch):
    from tests.service import test_tpe_multi_preparation_cpu as preparation

    (tmp_path / "retry-example").mkdir()
    monkeypatch.setattr(chain, "test_actual_vector_candidates_stop_then_readonly_final_verification", lambda *a, **k: None)
    monkeypatch.setattr(preparation, "ProductionOrderRepository",
                        lambda root: SimpleNamespace(get_run=lambda key: {"status": "succeeded"}))
    with pytest.raises(AssertionError):
        preparation.test_actual_vector_preparation_failure_closes(tmp_path, monkeypatch, "verification", "failed")
