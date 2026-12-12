"""Spawn-facing guards must not import unrelated HTTP/test fixture graphs."""
from dsnnml.export.torchscript import torchscript_export
import os
import base64
import pickle
from pathlib import Path
import subprocess
import sys


def test_delivery_guard_import_does_not_load_test_fixtures_or_http():
    from tests.service import test_tpe_multi_delivery_dispatch as original_callsite

    root = Path(__file__).resolve().parents[2]
    payload = base64.b64encode(pickle.dumps([
        getattr(original_callsite, name) for name in ('_verify', '_prepare', '_export', '_publish')
    ])).decode('ascii')
    code = '''
import base64
import importlib
import importlib.abc
import pickle
import sys
sys.path.insert(0, sys.argv[1])
class ForbiddenImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('fastapi', 'pytest', 'tests.service.test_')):
            raise AssertionError('worker imported unrelated fixtures: ' + fullname)
sys.meta_path.insert(0, ForbiddenImports())
functions = pickle.loads(base64.b64decode(sys.argv[2]))
for function in functions:
    assert function.__module__ == 'tests.service.tpe_delivery_worker_guards'
    assert pickle.loads(pickle.dumps(function)) is function
'''
    result = subprocess.run([sys.executable, '-I', '-B', '-X', 'utf8', '-c', code, str(root), payload],
                            cwd=str(root), capture_output=True, text=True, timeout=60,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES=''))
    assert result.returncode == 0, result.stderr


def test_delivery_guards_preserve_forbidden_updates_and_export(monkeypatch):
    import pytest
    import torch
    from tests.service import tpe_delivery_worker_guards as guards

    original = torch.optim.Adam.step, torch.optim.SGD.step, torch.onnx.export
    try:
        for name, target, export in (
                ('_verify', '_verification_worker', False),
                ('_prepare', '_preparation_worker', False),
                ('_export', '_export_worker', True),
                ('_publish', '_publication_worker', False)):
            torch.onnx.export = original[2]
            context = object()

            def check(received):
                assert received is context
                for update in (torch.optim.Adam.step, torch.optim.SGD.step):
                    with pytest.raises(AssertionError, match='attempted training'):
                        update()
                if export:
                    assert torch.onnx.export is original[2]
                else:
                    with pytest.raises(AssertionError, match='preparation export'):
                        torchscript_export()
                return context

            monkeypatch.setattr(guards.dispatch, target, check)
            assert getattr(guards, name)(context) is context
    finally:
        torch.optim.Adam.step, torch.optim.SGD.step, torch.onnx.export = original
