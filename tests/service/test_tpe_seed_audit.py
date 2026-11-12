"""Byte-fenced operation-local reuse controls; not numerical proof fixtures."""

import os
import subprocess

import pytest

from dsnnml._paths import io_path
from dsnnml.service.tpe_delivery_audit import audit_scope
from dsnnml.service.tpe_seed_audit import reuse_seeded_evidence
from tests.service.test_tpe_seed_root_execution import registered_root


@pytest.mark.parametrize("long_path", [False, True])
@pytest.mark.parametrize("change", ["none", "bytes", "record", "dataset"])
def test_reuse_checks_actual_bytes_identity_and_repository(tmp_path, change, long_path):
    repository = registered_root(tmp_path)
    path = tmp_path / "run/extra-proof"
    if long_path:
        path = tmp_path / "run" / ("a" * 90) / ("b" * 90) / ("c" * 90) / "extra-proof"
        assert len(str(path)) > 260
        io_path(path.parent).mkdir(parents=True)
    path = io_path(path)
    path.write_bytes(b"original")
    calls = []

    @reuse_seeded_evidence
    def inspect(repository, root, run_id, *, cancellation_token=None, _closed=False):
        calls.append(True)
        return {"example": [1], "numerical_proof": False}

    @audit_scope
    def observe():
        value = inspect(repository, tmp_path, "run", _closed=True)
        value["example"].append(9)
        if change == "bytes":
            path.write_bytes(b"modified")  # Same length, no metadata-only reuse.
        elif change == "record":
            repository.upsert_run({**repository.get_run("run"), "note": "changed"})
        elif change == "dataset":
            data = tmp_path / "data.npz"
            content = data.read_bytes()
            data.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        if change == "none":
            assert inspect(repository, tmp_path, "run", _closed=True) == {"example": [1], "numerical_proof": False}
        else:
            with pytest.raises(ValueError):
                inspect(repository, tmp_path, "run", _closed=True)
    observe()
    assert len(calls) == 1
    if change == "none":
        inspect(repository, tmp_path, "run", _closed=True)
        assert len(calls) == 2  # Never reuse outside the synchronous operation.


def test_optional_snapshot_limit_falls_back_to_full_validation(tmp_path, monkeypatch):
    repository = registered_root(tmp_path)
    monkeypatch.setattr("dsnnml.service.tpe_delivery_audit._MAX_ENTRIES", 1)
    calls = []
    @reuse_seeded_evidence
    def inspect(repository, root, run_id, *, cancellation_token=None):
        calls.append(True)
        return {"numerical_proof": False}
    @audit_scope
    def observe():
        inspect(repository, tmp_path, "run")
        inspect(repository, tmp_path, "run")
    observe()
    assert len(calls) == 2


@pytest.mark.skipif(os.name != "nt", reason="Windows junction guard")
def test_junction_never_returns_a_previously_reused_proof(tmp_path):
    repository = registered_root(tmp_path)
    target = tmp_path / "outside-run"
    target.mkdir()
    (target / "untrusted").write_bytes(b"not owned by run")
    calls = []

    @reuse_seeded_evidence
    def inspect(repository, root, run_id, *, cancellation_token=None):
        calls.append(True)
        if len(calls) > 1:
            raise ValueError("complete validator refuses redirected evidence")
        return {"numerical_proof": False}

    @audit_scope
    def observe():
        inspect(repository, tmp_path, "run")
        link = tmp_path / "run" / "redirect"
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                                capture_output=True)
        assert result.returncode == 0, result.stderr
        # The optional snapshot must defer to complete validation, not return
        # the earlier observation. This fixture is not numerical authority.
        with pytest.raises(ValueError, match="complete validator refuses"):
            inspect(repository, tmp_path, "run")

    observe()
    assert len(calls) == 2


def test_long_path_cached_observation_still_honors_deadline(tmp_path):
    repository = registered_root(tmp_path)
    path = tmp_path / "run" / ("a" * 90) / ("b" * 90) / ("c" * 90)
    io_path(path).mkdir(parents=True)
    io_path(path / "evidence").write_bytes(b"unchanged")
    calls = []

    class Deadline:
        expired = False

        def raise_if_requested(self, point):
            if self.expired:
                raise TimeoutError("test deadline exhausted")

    @reuse_seeded_evidence
    def inspect(repository, root, run_id, *, cancellation_token=None):
        calls.append(True)
        return {"numerical_proof": False}

    @audit_scope
    def observe():
        token = Deadline()
        inspect(repository, tmp_path, "run", cancellation_token=token)
        inspect(repository, tmp_path, "run", cancellation_token=token)
        token.expired = True
        with pytest.raises(TimeoutError, match="test deadline exhausted"):
            inspect(repository, tmp_path, "run", cancellation_token=token)

    observe()
    assert len(calls) == 1
