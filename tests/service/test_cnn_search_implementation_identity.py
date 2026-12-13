"""Checkpoint implementation identity checks; no training or worker launch."""

import hashlib
from pathlib import Path

import pytest

from dsnnml.service.cnn_parallel_execution import parallel_search_identity
from dsnnml.service.cnn_search_resume import search_identity
from tests.service.test_cnn_resume import _context, _data
from tests.service.test_cnn_search import spec


@pytest.mark.parametrize("identity", [search_identity, parallel_search_identity])
@pytest.mark.parametrize("relative", [
    "_paths.py", "training/resume_checkpoint.py", "service/checkpoint_integrity.py", "domain/cnn_parameters.py",
])
def test_checkpoint_dependencies_are_pinned(tmp_path, monkeypatch, identity, relative):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"),
                       parameters={"epochs": 2, "hpo": spec()})
    root = Path(__file__).resolve().parents[2] / "dsnnml"
    dependency = root / relative
    original = Path.read_bytes
    before = identity(context)
    assert before["implementation"][dependency.name] == hashlib.sha256(original(dependency)).hexdigest()

    def changed(path):
        value = original(path)
        return value + b"\n# simulated implementation change\n" if path == dependency else value

    # Change the observed bytes only; never edit source files or train a model.
    monkeypatch.setattr(Path, "read_bytes", changed)
    after = identity(context)
    assert after["implementation"][dependency.name] != before["implementation"][dependency.name]
    before["implementation"].pop(dependency.name)
    after["implementation"].pop(dependency.name)
    assert after == before


@pytest.mark.parametrize('relative', ['service/linux_search_supervision.py', 'service/linux_search_evidence.py',
    'service/linux_search_lineage.py', 'service/_linux_preview_guardian.py', 'service/pod_process_identity.py',
    'service/cnn_search_supervision.py'])
def test_linux_supervision_dependencies_are_pinned(tmp_path, monkeypatch, relative):
    test_checkpoint_dependencies_are_pinned(tmp_path, monkeypatch, search_identity, relative)
