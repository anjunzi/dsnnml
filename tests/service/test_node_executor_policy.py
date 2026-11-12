from __future__ import annotations

import pickle

import pytest

from dsnnml.service.node_executor_policy import (
    PROCESS_CAPABLE_COMPONENTS,
    NodeExecutorKind,
    NodeExecutorPolicy,
)
from dsnnml.service.node_runner import NodeExecutionEnvelope


def _envelope(
    component="PODReducer",
    node_id="pod",
):
    return NodeExecutionEnvelope(
        graph_id="graph-1",
        component=component,
        node_id=node_id,
        stage_id="stage-1",
    )


def test_default_executor_policy_keeps_production_component_in_process():
    selection = NodeExecutorPolicy().select(
        _envelope(),
        process_isolation_enabled=True,
        has_local_payload=False,
    )

    assert selection.executor is NodeExecutorKind.NODE_PROCESS
    assert selection.reason == "component_process_capable"
    assert "PODReducer" in PROCESS_CAPABLE_COMPONENTS


def test_executor_policy_keeps_unknown_component_inline():
    selection = NodeExecutorPolicy().select(
        _envelope("CustomTransform", "transform"),
        process_isolation_enabled=True,
        has_local_payload=False,
    )

    assert selection.executor is NodeExecutorKind.INLINE
    assert selection.reason == "component_inline_only"


@pytest.mark.parametrize(
    ("process_isolation_enabled", "has_local_payload", "reason"),
    [
        (False, False, "process_isolation_disabled"),
        (True, True, "local_payload_requires_inline"),
    ],
)
def test_executor_policy_safety_constraints_force_inline(
    process_isolation_enabled,
    has_local_payload,
    reason,
):
    selection = NodeExecutorPolicy().select(
        _envelope(),
        process_isolation_enabled=process_isolation_enabled,
        has_local_payload=has_local_payload,
    )

    assert selection.executor is NodeExecutorKind.INLINE
    assert selection.reason == reason


def test_executor_policy_applies_service_owned_node_override():
    policy = NodeExecutorPolicy(node_overrides={"pod": "inline"})

    selection = policy.select(
        _envelope(),
        process_isolation_enabled=True,
        has_local_payload=False,
    )

    assert selection.executor is NodeExecutorKind.INLINE
    assert selection.reason == "node_override_inline"


def test_executor_policy_rejects_process_override_without_handler():
    policy = NodeExecutorPolicy(
        node_overrides={"custom": NodeExecutorKind.NODE_PROCESS}
    )

    with pytest.raises(ValueError, match="without a spawn-safe handler"):
        policy.select(
            _envelope("CustomTransform", "custom"),
            process_isolation_enabled=True,
            has_local_payload=False,
        )


def test_executor_policy_does_not_accept_unimplemented_remote_backend():
    with pytest.raises(ValueError, match="unsupported node executor override"):
        NodeExecutorPolicy(node_overrides={"pod": "remote"})


def test_executor_policy_rejects_component_without_spawn_handler():
    with pytest.raises(ValueError, match="do not have spawn-safe handlers"):
        NodeExecutorPolicy(
            process_components=frozenset({"CustomTransform"})
        )


def test_executor_policy_is_pickle_safe_for_windows_spawn():
    policy = NodeExecutorPolicy(node_overrides={"pod": "inline"})

    restored = pickle.loads(pickle.dumps(policy))

    assert restored.node_overrides == {"pod": NodeExecutorKind.INLINE}


def test_cnn_grid_regression_defaults_to_isolated_node_process():
    selection = NodeExecutorPolicy().select(
        _envelope("CNNFieldEncoder", "cnn"),
        process_isolation_enabled=True, has_local_payload=False,
    )
    assert selection.executor is NodeExecutorKind.NODE_PROCESS
    assert "CNNFieldEncoder" in PROCESS_CAPABLE_COMPONENTS


@pytest.mark.parametrize("override", ["inline", "node_process"])
@pytest.mark.parametrize("isolated,local,reason", [
    (False, False, "process_isolation_disabled"),
    (False, True, "process_isolation_disabled"),
    (True, True, "local_payload_requires_inline"),
])
def test_service_override_cannot_bypass_hard_constraints(override, isolated, local, reason):
    supplied = {"pod": override}
    policy = NodeExecutorPolicy(node_overrides=supplied)
    selection = policy.select(_envelope(), process_isolation_enabled=isolated, has_local_payload=local)
    assert selection.executor is NodeExecutorKind.INLINE
    assert selection.reason == reason
    assert supplied == {"pod": override}
    assert policy.node_overrides == {"pod": NodeExecutorKind(override)}


@pytest.mark.parametrize("flag,value", [
    ("process_isolation_enabled", 1), ("process_isolation_enabled", "false"),
    ("has_local_payload", 0), ("has_local_payload", "false"),
])
def test_policy_rejects_truthy_or_falsy_non_boolean_flags(flag, value):
    flags = {"process_isolation_enabled": True, "has_local_payload": False}
    flags[flag] = value
    with pytest.raises(TypeError, match=flag + " must be a boolean"):
        NodeExecutorPolicy(node_overrides={"pod": "node_process"}).select(_envelope(), **flags)
