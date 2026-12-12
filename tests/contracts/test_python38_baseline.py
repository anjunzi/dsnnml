"""Metadata identifies the controlled Python 3.8 compatibility baseline."""
from pathlib import Path

import tomli as tomllib
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet


def test_package_metadata_targets_only_python38_compatibility_stack():
    root = Path(__file__).resolve().parents[2]
    metadata = tomllib.loads((root / 'pyproject.toml').read_text('utf-8'))
    supported = SpecifierSet(metadata['project']['requires-python'])
    assert supported.contains('3.8.20')
    assert all(not supported.contains(value) for value in ('3.9.0', '3.12.16', '3.13.0'))
    requirements = [Requirement(line) for line in metadata['project']['dependencies']]
    torch = next(req for req in requirements if req.name == 'torch')
    assert torch.specifier.contains('2.4.1+cpu')
    assert torch.specifier.contains('2.4.1+cu121')
    assert not torch.specifier.contains('2.15.0')
    assert not torch.specifier.contains('2.14.1')
    assert all(req.marker is None for req in requirements)
    assert metadata['tool']['ruff']['target-version'] == 'py38'
