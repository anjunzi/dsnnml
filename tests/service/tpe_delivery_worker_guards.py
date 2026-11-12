"""Spawn-only delivery guards; keep HTTP and fixture imports in the parent.

These helpers change no service behavior. Every child still opens the original
executor and forbids optimizer updates; only the export stage may export ONNX.
"""
from dsnnml.service import tpe_multi_delivery_dispatch as dispatch


def _guard(function, context, *, export=False):
    import torch

    def forbidden(*args, **kwargs):
        raise AssertionError("delivery recovery attempted training or preparation export")
    torch.optim.Adam.step = torch.optim.SGD.step = forbidden
    if not export:
        torch.onnx.export = forbidden
    return function(context)


def _verify(context):
    return _guard(dispatch._verification_worker, context)


def _prepare(context):
    return _guard(dispatch._preparation_worker, context)


def _export(context):
    return _guard(dispatch._export_worker, context, export=True)


def _publish(context):
    return _guard(dispatch._publication_worker, context)
