"""Target-version marker evaluation, entirely synthetic and without pip."""

from email.message import Message

import pytest

from dsnnml.service.wheel_dependencies import verify_dependency_closure


def _headers(*requirements, python_spec=None):
    headers = Message()
    for requirement in requirements:
        headers['Requires-Dist'] = requirement
    if python_spec:
        headers['Requires-Python'] = python_spec
    return headers


@pytest.mark.parametrize('target', ['3.8.20', '3.12.10'])
def test_minor_and_full_markers_match_the_explicit_target(target):
    minor = '.'.join(target.split('.')[:2])
    marker = 'python_version == "' + minor + '" and python_full_version == "' + target + '"'
    metadata = {'parent': _headers('required>=2; ' + marker)}
    with pytest.raises(ValueError, match='missing dependency required'):
        verify_dependency_closure(metadata, {'parent': '1'}, python_version=target)
    metadata['required'] = _headers()
    with pytest.raises(ValueError, match='dependency version conflict'):
        verify_dependency_closure(metadata, {'parent': '1', 'required': '1'}, python_version=target)
    assert verify_dependency_closure(metadata, {'parent': '1', 'required': '2'}, python_version=target) is None


@pytest.mark.parametrize('target,other', [('3.8.20', '3.12'), ('3.12.10', '3.8')])
def test_other_interpreter_dependencies_are_not_activated(target, other):
    headers = _headers('absent; python_version == "' + other + '"')
    assert verify_dependency_closure({'parent': headers}, {'parent': '1'}, python_version=target) is None


@pytest.mark.parametrize('target', ['3.8.20', '3.12.10'])
def test_requires_python_uses_the_same_full_target(target):
    metadata = {'parent': _headers(python_spec='==' + target)}
    assert verify_dependency_closure(metadata, {'parent': '1'}, python_version=target) is None
    metadata['parent'] = _headers(python_spec='!=' + target)
    with pytest.raises(ValueError, match='Requires-Python incompatible'):
        verify_dependency_closure(metadata, {'parent': '1'}, python_version=target)
