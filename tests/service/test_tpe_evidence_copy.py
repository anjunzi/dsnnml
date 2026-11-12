"""Typed evidence copies preserve aliasing and detach every mutable result."""
import copy

import pytest

from dsnnml.service import tpe_delivery_audit as audit


def test_nested_proof_copy_uses_builtin_fast_path_without_generic_dispatch(monkeypatch, tmp_path):
    generic, calls = copy.deepcopy, []

    def counted(value):
        calls.append(1)
        return generic(value)

    monkeypatch.setattr(audit.copy, "deepcopy", counted)
    records = ({"run": {"job_id": "root", "values": [True, 1, 1.0, None]}},)
    snapshot = (records, (("root", (("file", "hash"),)),), "identity")
    repo = object()

    @audit.audit_scope
    def operation():
        def inspect():
            return audit._reuse_observation(repo, "copy-probe", lambda: {"values": [1]},
                                            lambda: snapshot, coverage_root=tmp_path)
        inspect()["values"].append(2)
        assert inspect() == {"values": [1]}

    operation()
    assert calls == [], "builtin evidence unnecessarily uses generic deepcopy dispatch"


def test_copy_preserves_exact_types_aliases_and_mutable_isolation():
    shared = [True, 1, 1.0, "1", None, b"1"]
    immutable = (("root", (("a", "file", "hash"),)), "identity")
    original = ({"first": shared, "again": shared}, shared, immutable)
    cloned = audit._copy_evidence(original)
    assert cloned == original and cloned is not original
    assert cloned[0]["first"] is cloned[0]["again"] is cloned[1]
    assert cloned[1] is not shared and cloned[2] is immutable
    assert [type(value) for value in cloned[1]] == [type(value) for value in shared]
    cloned[1].append("changed")
    assert len(shared) == 6


@pytest.mark.parametrize("kind", ["list", "dict", "tuple"])
def test_copy_retains_cycles_without_exposing_original(kind):
    if kind == "list":
        original = []
        original.append(original)
        cloned = audit._copy_evidence(original)
        assert cloned is cloned[0] and cloned is not original
    elif kind == "dict":
        original = {}
        original["self"] = original
        cloned = audit._copy_evidence(original)
        assert cloned is cloned["self"] and cloned is not original
    else:
        child = []
        original = (child,)
        child.append(original)
        cloned = audit._copy_evidence(original)
        assert cloned[0][0] is cloned and cloned[0] is not child


@pytest.mark.parametrize("kind", ["subclass", "non_string_key", "custom"])
def test_non_builtin_values_use_original_copy_semantics(kind):
    class Record(dict):
        pass

    class Custom:
        def __deepcopy__(self, memo):
            result = Custom()
            result.copied = True
            return result

    shared = [1]
    value = {"subclass": Record(a=shared), "non_string_key": {1: shared}, "custom": Custom()}[kind]
    original = [value, value]
    cloned = audit._copy_evidence(original)
    assert type(cloned[0]) is type(value)
    assert cloned[0] is cloned[1] and cloned[0] is not value
    if kind == "custom":
        assert cloned[0].copied
    else:
        assert cloned == original
