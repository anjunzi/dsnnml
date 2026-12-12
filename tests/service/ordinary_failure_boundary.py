"""Picklable failure injection inside the real, supervised ordinary node."""

import builtins
import json
import os
from dataclasses import replace
from functools import partial
from pathlib import Path

from dsnnml._paths import plain_path
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner


def _run(context, window):
    if window == 'cnn_export':
        import torch
        original_export = torch.onnx.export

        def failed_export(*args, **kwargs):
            raise OSError('strict retry fixture export failure')

        torch.onnx.export = failed_export
        try:
            return build_production_node_runner(context.component).run(context)
        finally:
            torch.onnx.export = original_export
    if window == 'field_epoch':
        class Fault:
            def raise_if_requested(self, safe_point=''):
                if context.cancellation_token is not None:
                    context.cancellation_token.raise_if_requested(safe_point)
                if safe_point == 'field_surrogate_epoch_complete':
                    raise RuntimeError('injected ordinary field epoch failure')
        return build_production_node_runner(context.component).run(replace(context, cancellation_token=Fault()))
    real_replace, real_open = os.replace, builtins.open
    def replace_file(source, destination, *args, **kwargs):
        target = plain_path(destination)
        if window == 'batch' and target.parent.name == 'in_progress' and target.name.endswith('-resume.json'):
            manifest = json.loads(Path(source).read_text(encoding='utf-8'))
            if manifest['completed_epoch'] == 0 and manifest.get('completed_batches') == 2:
                raise OSError('LSTM batch pointer outage')
        return real_replace(source, destination, *args, **kwargs)
    def open_file(file, mode='r', *args, **kwargs):
        if window == 'export' and isinstance(file, (str, os.PathLike)) and 'w' in mode:
            if plain_path(file) == context.runtime.local_workspace() / 'onnx/blackbox_step.onnx':
                raise OSError('LSTM export outage')
        return real_open(file, mode, *args, **kwargs)
    os.replace, builtins.open = replace_file, open_file
    try:
        return build_production_node_runner(context.component).run(context)
    finally:
        os.replace, builtins.open = real_replace, real_open


def registry(component, window):
    result = NodeRunnerRegistry()
    result.register(FunctionNodeRunner(component, partial(_run, window=window)))
    return result


def runner(window):
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(registry, window=window)))
    return DefaultJobRunner(execution_backends=backends)
