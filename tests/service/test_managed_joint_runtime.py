"""Real retry preparation must refuse protected source replicas before reading."""
import hashlib
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_managed_joint_progress import failed_candidate as failed_candidate


@pytest.mark.parametrize("failed_candidate", ["thread"], indirect=True)
def test_joint_runtime_refuses_source_protected_during_delivery_path_check(failed_candidate, monkeypatch):
    _refuses_runtime_source(failed_candidate, monkeypatch)


@pytest.mark.parametrize("failed_candidate", ["thread"], indirect=True)
@pytest.mark.parametrize("closed", ["status.json", "order.json"])
def test_joint_runtime_refuses_source_protected_after_close(failed_candidate, monkeypatch, closed):
    _refuses_runtime_source(failed_candidate, monkeypatch, closed=closed)


def _refuses_runtime_source(failed_candidate, monkeypatch, *, closed=None):
    api, jobs, _, source = failed_candidate
    key = "runtime-protection"
    retry = "retry-" + hashlib.sha256(f"{source}\0{key}".encode()).hexdigest()[:20]
    trigger = jobs / retry / "card.json"
    source_root = jobs / source
    resolve, opener, armed, fired, unsafe_reads = Path.resolve, Path.open, [], [], []

    def protect(path):
        with opener(source_root / ".maintainer-store.json", "x") as stream:
            stream.write('{"contract":"unverifiable-synthetic-storage"}')
        fired.append(path)

    def resolve_path(path, *args, **kwargs):
        result = resolve(path, *args, **kwargs)
        if path == trigger and not armed:
            armed.append(path)
            if closed is None:
                protect(path)
        return result

    @contextmanager
    def after_close(stream, path):
        with stream:
            yield stream
        protect(path)

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if fired and "r" in mode and path in {source_root / "order.json", source_root / "status.json"}:
            unsafe_reads.append(path.name)
        stream = opener(path, *args, **kwargs)
        if closed and armed and not fired and "r" in mode and path == source_root / closed:
            return after_close(stream, path)
        return stream

    with monkeypatch.context() as boundary:
        boundary.setattr(Path, "resolve", resolve_path)
        boundary.setattr(Path, "open", open_file)
        accepted = api.post(f"/jobs/{source}/retry", json=dict(idempotency_key=key))
        assert accepted.status_code == 202 and accepted.json()["job_id"] == retry, accepted.text
        done = wait_for_job(api, retry)
    assert armed == [trigger] and fired == [source_root / closed if closed else trigger], done
    assert not unsafe_reads, unsafe_reads
    assert done["status"] == "failed" and "维护任务卷" in done["error"], done
    assert not [e for e in api.get(f"/jobs/{retry}/events").json() if e["event"] == "epoch"]
    assert api.get(f"/jobs/{retry}/model").status_code != 200
    assert len(api.get("/jobs").json()["jobs"]) == 3
