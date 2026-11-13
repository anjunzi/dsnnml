"""Owned node delivery failure and optimizer guard; no synthetic authority."""

from functools import partial

from dsnnml.service.node_execution_backend import NodeProcessExecutionBackend
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry


def _run(context, fail_delivery, forbid_updates):
    import torch

    from dsnnml.service import cnn_temporal_delivery
    from dsnnml.service.cnn_temporal_execution import execute_cnn_temporal_node

    produce, step = cnn_temporal_delivery._produce, torch.optim.Adam.step

    def failed(*args, **kwargs):
        raise OSError("test native CNN delivery failure")

    def forbidden(*args, **kwargs):
        raise AssertionError("completed CNN temporal recovery attempted an optimizer update")

    if fail_delivery:
        cnn_temporal_delivery._produce = failed
    if forbid_updates:
        torch.optim.Adam.step = forbidden
    try:
        return execute_cnn_temporal_node(context)
    finally:
        cnn_temporal_delivery._produce, torch.optim.Adam.step = produce, step


def _registry(component, fail_delivery, forbid_updates):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_run, fail_delivery=fail_delivery,
                                                           forbid_updates=forbid_updates)))
    return registry


def backend(unused_factory, *, fail_delivery=True, forbid_updates=False):
    return NodeProcessExecutionBackend(partial(_registry, fail_delivery=fail_delivery,
                                              forbid_updates=forbid_updates))
