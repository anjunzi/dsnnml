"""Bounded CPU recovery and semantic evidence for designed field physics."""

import pytest

from dsnnml.domain.algorithm_definition import validate_algorithm_definition
from dsnnml.models.gnn_designed import gnn_config_from_snapshot
from tests.service import test_gnn_batch_api as batches
from tests.service import test_gnn_batch_delivery as delivery
from tests.service import test_gnn_batch_lifecycle as lifecycle
from tests.service import test_gnn_candidate_api as candidates
from tests.service import test_gnn_physics_api as physics
from tests.service import test_gnn_snapshot_api as snapshots
from tests.service.test_derived_field_cpu_chain import assert_native_identity
from tests.service.test_derived_field_cpu_chain import request as derived_request
from tests.service.test_gnn_designed_chain import request as custom_request


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("aggregator", ["sage", "gat"])
@pytest.mark.parametrize("candidate", [False, True])
def test_fixed_physics_epoch_recovery(tmp_path, monkeypatch, derived, aggregator, candidate):
    factory = derived_request if derived else custom_request
    module = candidates if candidate else snapshots
    monkeypatch.setattr(module, "request", lambda root, **kw: factory(root, **dict(kw, aggregator=aggregator)))
    if candidate:
        candidates.test_own_epoch_retry_and_other_candidate_isolation(tmp_path, monkeypatch, True)
    else:
        snapshots.test_native_save_failure_preserves_final_epoch_for_retry(tmp_path, monkeypatch, True, None)
    if derived:
        assert_native_identity(tmp_path)


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_fixed_physics_automatic_rank_export(tmp_path, monkeypatch, aggregator):
    def automatic(root, **kwargs):
        body = derived_request(root, **kwargs)
        node = next(n for n in body["recipe_snapshot"]["nodes"] if n["component"] == "PODReducer")
        definition = node["parameters"]["component_definition"]
        definition.pop("definition_sha256")
        definition["configuration"]["n_modes"] = None
        node["parameters"]["component_definition"] = validate_algorithm_definition(definition, require_digest=False)
        return body

    monkeypatch.setattr(snapshots, "request", automatic)
    monkeypatch.setattr(snapshots, "GNNTopologyConfig", lambda **kw: gnn_config_from_snapshot(kw))
    snapshots.test_real_graph_exports_portable_snapshot_without_opening_candidates(tmp_path, "cpu", aggregator, True)
    assert_native_identity(tmp_path)


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("problem", ["missing", "changed_operator"])
def test_parent_physics_evidence_rejected(tmp_path, monkeypatch, derived, problem):
    monkeypatch.setattr(candidates, "request", derived_request if derived else custom_request)
    physics.test_readonly_preflight_rejects_parent_without_valid_physics_evidence(tmp_path, problem)


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("problem", ["missing_physics", "changed_physics"])
def test_resume_physics_evidence_rejected(tmp_path, monkeypatch, derived, problem):
    monkeypatch.setattr(snapshots, "request", derived_request if derived else custom_request)
    snapshots.test_native_save_failure_preserves_final_epoch_for_retry(tmp_path, monkeypatch, True, problem)


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_candidate_batch_reopen(tmp_path, monkeypatch, derived, aggregator):
    factory = derived_request if derived else custom_request
    monkeypatch.setattr(candidates, "request", lambda root, **kw: factory(root, **dict(kw, aggregator=aggregator)))
    batches.test_candidate_batch_retry_after_service_reopen(tmp_path, monkeypatch, True)
    if derived:
        assert_native_identity(tmp_path)


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("mode", ["cancel", "corrupt", "delivery"])
def test_candidate_batch_lifecycle(tmp_path, monkeypatch, derived, mode):
    monkeypatch.setattr(candidates, "request", derived_request if derived else custom_request)
    if mode == "delivery":
        delivery.test_final_epoch_is_owned_by_each_retry_before_delivery(tmp_path, monkeypatch, "physics")
    else:
        lifecycle.test_candidate_batch_cancel_or_corrupt_source(tmp_path, monkeypatch, "physics", mode)
