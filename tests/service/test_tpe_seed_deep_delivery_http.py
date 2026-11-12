"""Finite deeper delivery-only lineages, not unlimited-depth acceptance."""

import os

import pytest


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows minimal CPU HTTP")
@pytest.mark.parametrize("total_runs,stages", [
    (6, ("import", "import", "export", "publication")),
    (8, ("import", "import", "export", "import", "publication", "export")),
])
def test_deeper_root_delivery_lineage_preserves_ancestors_and_budget(tmp_path, monkeypatch, total_runs, stages):
    from tests.service.test_tpe_seed_root_delivery_failure import (
        test_closed_root_delivery_recovers_via_http_without_training as recover,
    )

    assert len(stages) + 2 == total_runs
    check = None
    if total_runs == 8:
        from dsnnml._paths import io_path
        from tests.service.seeded_deep_delivery_checks import assert_ancestor_tampering_rejected

        # Exercise the original long-root failure, not only long descendants.
        tmp_path = tmp_path / ("long-path-" + "x" * 72)
        tmp_path.mkdir()
        check = assert_ancestor_tampering_rejected
    recover(tmp_path, monkeypatch, "export", "multigeneration", failure_stages=stages,
            before_final_retry=check)
    if total_runs == 8:
        assert any(len(str(path)) > 260 for path in io_path(tmp_path).rglob("*.pt"))
