"""Historical repository read contract and query amplification; no training."""

import copy

import pytest

from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader
from tests.service.test_tpe_seed_root_execution import registered_root


@pytest.mark.parametrize("layers", [1, 3, 6, 8])
def test_nested_reads_keep_views_and_live_authority_without_query_explosion(tmp_path, layers):
    owner = registered_root(tmp_path)
    original = owner.get_run("run")
    for name in ("second", "third"):
        owner.upsert_run({**original, "job_id": name})

    class ObservedRepository(ReadOnlyRunRepository):
        calls = 0

        def get_run_with_order(self, run_id):
            self.calls += 1
            return super().get_run_with_order(run_id)

    repository = ObservedRepository(owner.db_path)
    actual = [repository.get_run_with_order(name) for name in ("run", "second", "third")]
    reader = repository
    for index in range(layers):
        frozen = copy.deepcopy(actual)
        for item in frozen:
            item["run"]["error"] = "historical-stage-" + str(index)
        reader = _FrozenCompletionReader(reader, actual, frozen, None)
        actual = frozen

    repository.calls = 0
    result = reader.get_run_with_order("run")
    assert result["run"]["error"] == "historical-stage-" + str(layers - 1)
    assert repository.calls <= 3 * layers  # Bound repository workload, not wall time.
    result["run"]["error"] = "caller-mutation"
    prior_calls = repository.calls
    assert reader.get_run_with_order("run")["run"]["error"] == "historical-stage-" + str(layers - 1)
    assert repository.calls > prior_calls  # A fresh call must reread live authority.
    owner.upsert_run({**owner.get_run("third"), "error": "changed committed ancestor"})
    with pytest.raises(ValueError, match="authority changed"):
        reader.get_run_with_order("run")


def test_intermediate_view_mismatch_is_not_flattened_away(tmp_path):
    owner = registered_root(tmp_path)
    committed = owner.get_run_with_order("run")
    historical = copy.deepcopy(committed)
    historical["run"]["error"] = "earlier view"
    inner = _FrozenCompletionReader(owner, [committed], [historical], None)
    outer = _FrozenCompletionReader(inner, [committed], [committed], None)
    with pytest.raises(ValueError, match="authority changed"):
        outer.get_run_with_order("run")


@pytest.mark.parametrize("inner_cancel", [False, True])
def test_each_layer_cancellation_is_still_checked(tmp_path, inner_cancel):
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken

    owner = registered_root(tmp_path)
    record = owner.get_run_with_order("run")
    token = CancellationToken()
    inner = _FrozenCompletionReader(owner, [record], [record], token if inner_cancel else None)
    outer = _FrozenCompletionReader(inner, [record], [record], None if inner_cancel else token)
    assert outer.get_run_with_order("run") == record
    token.request("cancel historical observation")
    with pytest.raises(CancellationRequested):
        outer.get_run_with_order("run")


def test_custom_reader_checks_and_unbound_runs_are_not_bypassed(tmp_path):
    owner = registered_root(tmp_path)
    record = owner.get_run_with_order("run")

    class CustomReader(_FrozenCompletionReader):
        refuse = False

        def get_run_with_order(self, run_id):
            if self.refuse:
                raise ValueError("custom reader refuses")
            return super().get_run_with_order(run_id)

    inner = CustomReader(owner, [record], [record], None)
    outer = _FrozenCompletionReader(inner, [record], [record], None)
    assert outer.get_run_with_order("run") == record
    with pytest.raises(ValueError, match="unbound Run"):
        outer.get_run_with_order("missing")
    inner.refuse = True
    with pytest.raises(ValueError, match="custom reader refuses"):
        outer.get_run_with_order("run")


def test_closed_root_status_still_rechecks_protected_bytes(tmp_path):
    from dsnnml.service.tpe_seed_root_delivery_failure import _ClosedRootReader

    owner = registered_root(tmp_path)
    record = owner.get_run_with_order("run")
    path = tmp_path / "closure-proof"
    path.write_bytes(b"original")
    inner = _ClosedRootReader(owner, record, record, [path], [b"original"], None)
    outer = _FrozenCompletionReader(inner, [record], [record], None)
    assert outer.historical_root_status("run")["job_id"] == "run"
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="replicas changed"):
        outer.historical_root_status("run")
