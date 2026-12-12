"""Keep the existing Python display and JSON value of service enums."""

import json

import pytest
from pydantic import TypeAdapter

from dsnnml.domain.execution import ExecutionShape
from dsnnml.domain.model_graph import ComponentKind, TrainingMode
from dsnnml.service.node_executor_policy import NodeExecutorKind
from dsnnml.service.remote_execution_protocol import RemoteNodeState


def test_node_executor_retains_public_class_documentation():
    assert NodeExecutorKind.__doc__ == "Execution backends that are implemented by the service today."


@pytest.mark.parametrize(
    ("member", "display", "value"),
    [
        (ExecutionShape.BLACKBOX, "ExecutionShape.BLACKBOX", "blackbox"),
        (ComponentKind.NEURAL_NETWORK, "ComponentKind.NEURAL_NETWORK", "neural_network"),
        (TrainingMode.STAGED, "TrainingMode.STAGED", "staged"),
        (NodeExecutorKind.NODE_PROCESS, "NodeExecutorKind.NODE_PROCESS", "node_process"),
        (RemoteNodeState.QUEUED, "RemoteNodeState.QUEUED", "queued"),
    ],
)
def test_string_enum_keeps_distinct_display_and_wire_value(member, display, value):
    assert str(member) == f"{member}" == display
    assert format(member, ">40") == format(display, ">40")
    assert member == value and hash(member) == hash(value)
    assert json.loads(json.dumps(member)) == value
    adapter = TypeAdapter(type(member))
    assert adapter.dump_json(member) == json.dumps(value).encode()
    assert adapter.validate_json(json.dumps(value)) is member
