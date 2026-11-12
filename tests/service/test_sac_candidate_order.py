"""Pure internal preparation and isolated SQLite transactions; never dispatch."""

from copy import deepcopy

import onnx  # noqa: F401 -- Windows native import order for shared fixture imports
import pytest

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.sac_candidate_order import (
    CHECKS,
    HASH_KEYS,
    prepare_sac_candidate_order,
    validate_prepared_sac_order,
)
from tests.domain.test_sac_semantics import declaration
from tests.service.test_sac_designed_training import custom_request
from tests.service.test_sac_preset_retraining import preset
from tests.service.test_sac_simulation import environment


@pytest.fixture(params=["preset", "designed"])
def inputs(tmp_path, request):
    artifact = environment(tmp_path / "data.npz").to_dict()
    raw = declaration()
    raw["state_variables"] = raw["state_variables"][:1]
    artifact["metadata"]["control_semantics"] = raw
    from dsnnml.domain.artifacts import ArtifactRef

    builder = preset if request.param == "preset" else custom_request
    original = builder(ArtifactRef.from_value(artifact))
    original["requested_delivery_format"] = "onnx"
    original["order_id"] = "parent-order"
    parent = dict(run=dict(job_id="parent", order_id="parent-order", status="succeeded", device="cpu"), order=original)
    request = dict(schema_version="1.0", environment=artifact,
        parameters=dict(episodes=2, horizon=4, batch_size=2, lr=.0001, seed=19))
    # Synthetic observations test only preparation, not real model eligibility.
    report = dict(job_id="parent", eligible=True, issues=[], submission_status="not_available",
        check_scope="candidate_files_and_configuration", checked=sorted(CHECKS),
        observed_hashes={key: "a" * 64 for key in HASH_KEYS})
    report["observed_hashes"]["candidate_environment"] = artifact["checksum"][7:]
    runtime = dict(device="cpu", torch_version="2.4.1", numpy_version="1.24.4", torch_threads=8)
    return parent, request, report, runtime


def test_deterministic_isolated_order_and_ordinary_gate(inputs):
    before = deepcopy(inputs)
    first = prepare_sac_candidate_order(*inputs, idempotency_key="key")
    assert validate_prepared_sac_order(first, *inputs, idempotency_key="key") == first
    assert inputs == before
    order = first["order"]
    assert order["order_id"] != inputs[0]["order"]["order_id"]
    spec = order["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"]
    assert spec["parent_job_id"] == "parent" and spec["runtime"] == inputs[3]
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    with pytest.raises(ValueError):
        GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    changed = deepcopy(inputs)
    changed[1]["parameters"]["seed"] = 20
    other = prepare_sac_candidate_order(*changed, idempotency_key="key")
    assert first["order"]["order_id"] == other["order"]["order_id"]
    assert first["reservation_key"] == other["reservation_key"]
    assert first["reservation_fingerprint"] != other["reservation_fingerprint"]


@pytest.mark.parametrize("fault", ["failed", "candidate", "unchecked", "hash", "dataset", "key", "edited"])
def test_invalid_preparation_rejected(inputs, fault):
    parent, request, report, runtime = inputs
    key = "key"
    if fault == "failed":
        parent["run"]["status"] = "failed"
    elif fault == "candidate":
        parent["run"]["internal_execution_contract"] = "candidate"
    elif fault == "unchecked":
        report["checked"].remove("sac_spawn_startup_runtime")
    elif fault == "hash":
        report["observed_hashes"]["model"] = "invalid"
    elif fault == "dataset":
        report["observed_hashes"]["candidate_environment"] = "0" * 64
    elif fault == "key":
        key = " "
    else:
        prepared = prepare_sac_candidate_order(*inputs, idempotency_key=key)
        prepared["order"]["recipe_snapshot"]["nodes"][0]["parameters"]["seed"] += 1
        with pytest.raises(ValueError):
            validate_prepared_sac_order(prepared, *inputs, idempotency_key=key)
        return
    with pytest.raises(ValueError):
        prepare_sac_candidate_order(parent, request, report, runtime, idempotency_key=key)


def test_existing_repository_replays_and_rejects_changed_request(inputs, tmp_path):
    from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository

    repository = ProductionOrderRepository(tmp_path / "jobs")
    prepared = prepare_sac_candidate_order(*inputs, idempotency_key="same-key")
    def reserve(value):
        order = value["order"]
        return repository.reserve(order=order, job_id="candidate-run",
            request_fingerprint=value["reservation_fingerprint"], idempotency_key=value["reservation_key"],
            initial_run=dict(job_id="candidate-run", order_id=order["order_id"], status="pending"))
    assert reserve(prepared)[1] is False
    assert reserve(prepared)[1] is True
    changed = deepcopy(inputs)
    changed[1]["parameters"]["lr"] = .002
    with pytest.raises(OrderConflictError):
        reserve(prepare_sac_candidate_order(*changed, idempotency_key="same-key"))


def test_atomic_reservation_rejects_changed_parent_without_partial_run(inputs, tmp_path):
    from dsnnml.service.order_repository import AuthorityChangedError, ProductionOrderRepository

    repository = ProductionOrderRepository(tmp_path / "guarded-jobs")
    parent, request, report, runtime = inputs
    pending = {**parent["run"], "status": "pending"}
    repository.reserve(order=parent["order"], job_id="parent", request_fingerprint="parent-fingerprint",
                       initial_run=pending, idempotency_key=None)
    repository.upsert_run(parent["run"])
    observed = repository.get_run_with_order("parent")
    prepared = prepare_sac_candidate_order(observed, request, report, runtime, idempotency_key="guarded")
    repository.upsert_run({**parent["run"], "status": "failed"})
    with pytest.raises(AuthorityChangedError):
        repository.reserve(order=prepared["order"], job_id="not-created",
            request_fingerprint=prepared["reservation_fingerprint"], idempotency_key=prepared["reservation_key"],
            initial_run=dict(job_id="not-created", order_id=prepared["order"]["order_id"], status="pending"),
            authority_observations=(observed,))
    assert repository.get_run("not-created") is None


def test_candidate_parent_creates_new_direct_identity_without_nested_marker(inputs):
    from dsnnml.service.sac_candidate_order import CONTRACT, _digest

    _, request, report, runtime = deepcopy(inputs)
    first = prepare_sac_candidate_order(*inputs, idempotency_key="first")["order"]
    parent = dict(order=first, run=dict(job_id="first-run", order_id=first["order_id"],
        status="succeeded", device="cpu", internal_execution_contract=CONTRACT))
    report["job_id"] = "first-run"
    before = deepcopy(parent)
    second = prepare_sac_candidate_order(parent, request, report, runtime, idempotency_key="second")["order"]
    spec = second["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"]
    assert spec["parent_job_id"] == "first-run" and spec["parent_order_sha256"] == _digest(first)
    assert spec["parent_order_id"] == first["order_id"] and second["order_id"] != first["order_id"]
    assert parent == before and "incremental" not in spec
    parent["run"].pop("internal_execution_contract")
    with pytest.raises(ValueError, match="contracts differ"):
        prepare_sac_candidate_order(parent, request, report, runtime, idempotency_key="second")
