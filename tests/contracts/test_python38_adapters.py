"""Runtime compatibility changes must preserve exporter and path semantics."""

from pathlib import PurePosixPath, PureWindowsPath

import pytest

from dsnnml._paths import is_relative_to, is_reparse_point
from dsnnml.export.torchscript import torchscript_export


@pytest.mark.parametrize("kind", [PurePosixPath, PureWindowsPath])
def test_containment_is_component_based_and_keeps_lexical_semantics(kind):
    assert is_relative_to(kind('root/child'), kind('root'))
    assert is_relative_to(kind('root'), kind('root'))
    assert not is_relative_to(kind('root-other/child'), kind('root'))
    assert not is_relative_to(kind('elsewhere/child'), kind('root'))
    # Like pathlib, callers must resolve when a filesystem boundary is needed.
    assert is_relative_to(kind('root/../elsewhere'), kind('root'))


def test_old_exporter_receives_no_unsupported_keyword(monkeypatch):
    import torch

    called = []
    def old_export(model, args, f, *, dynamic_axes):
        called.append((model, args, f, dynamic_axes))
        return 'old'
    monkeypatch.setattr(torch.onnx, 'export', old_export)
    axes = {'x_t': {0: 'batch'}, 'h_0': {1: 'batch'}}
    assert torchscript_export('model', 'inputs', 'path', dynamic_axes=axes, dynamo=False) == 'old'
    assert called == [('model', 'inputs', 'path', axes)]
    assert torch.onnx.export is old_export


def test_new_exporter_explicitly_disables_dynamo(monkeypatch):
    import torch

    def new_export(*args, dynamo=True, **kwargs):
        assert dynamo is False
        return kwargs
    monkeypatch.setattr(torch.onnx, 'export', new_export)
    assert torchscript_export('model', 'inputs', 'path', opset_version=18) == {'opset_version': 18}
    assert torch.onnx.export is new_export
    with pytest.raises(ValueError, match='TorchScript'):
        torchscript_export('model', 'inputs', 'path', dynamo=True)


def test_reparse_guard_rejects_junction_flag_and_propagates_io_errors(tmp_path):
    from types import SimpleNamespace

    assert is_reparse_point(SimpleNamespace(lstat=lambda: SimpleNamespace(st_file_attributes=0x400)))
    assert not is_reparse_point(tmp_path)
    assert not is_reparse_point(tmp_path / 'missing')
    def denied():
        raise PermissionError('synthetic denial')
    with pytest.raises(PermissionError):
        is_reparse_point(SimpleNamespace(lstat=denied))
