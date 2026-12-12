"""Strict temporal node recovery keeps evidence but refuses protected sources."""
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.temporal_checkpoint_validation import inspect_worker_body, inspection_body
from tests.service.test_temporal_checkpoint_provenance import destination
from tests.service.test_temporal_checkpoint_validation import completed
from tests.service.test_temporal_field_execution import run


def test_strict_temporal_refuses_protection_after_source_manifest_read(tmp_path, monkeypatch, manifest_read=1):
    root, target = tmp_path / "source", tmp_path / "target"
    root.mkdir()
    target.mkdir()
    context = completed(root)
    claim = inspect_worker_body(inspection_body(context))
    node = destination(context, target, claim)
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    progress = root / "checkpoints/in_progress"
    pointer, = progress.glob("*-resume.json")
    opener, fired, forbidden, opened = Path.open, [], [], []

    @contextmanager
    def close_then_protect(stream):
        with stream:
            yield stream
        with opener(progress / ".maintainer-store.json", "x") as marker:
            json.dump({"contract": "unverifiable-synthetic-storage"}, marker)
        fired.append(stream.closed)

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if fired and path.parent == progress and path.suffix in {".json", ".pt"} and path.name != ".maintainer-store.json":
            forbidden.append(str(path))
        stream = opener(path, *args, **kwargs)
        if path == pointer and "r" in mode:
            opened.append(True)
            if len(opened) == manifest_read and not fired:
                return close_then_protect(stream)
        return stream

    failure = None
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_file)
        try:
            run(node)
        except NodeExecutionError as exc:
            failure = exc
    assert fired == [True]
    assert failure is not None and "维护任务卷" in str(failure), str(failure)
    assert not forbidden, forbidden
    assert not (target / "events.jsonl").exists()
    assert not list(target.rglob("*-resume.json"))
    assert not list(target.rglob("*.onnx"))
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


def test_strict_temporal_second_manifest_read_cannot_reopen_payload(tmp_path, monkeypatch):
    test_strict_temporal_refuses_protection_after_source_manifest_read(tmp_path, monkeypatch, manifest_read=2)


def test_strict_temporal_final_source_manifest_read_refuses_protection(tmp_path, monkeypatch):
    test_strict_temporal_refuses_protection_after_source_manifest_read(tmp_path, monkeypatch, manifest_read=4)


def test_strict_temporal_empty_progress_protection_refuses_before_training(tmp_path, monkeypatch, scan_error=False):
    root, target = tmp_path / "source", tmp_path / "target"
    root.mkdir()
    target.mkdir()
    context = completed(root)
    claim = inspect_worker_body(inspection_body(context))
    node = destination(context, target, claim)
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    progress = target / "checkpoints/in_progress"
    scan, fired = os.scandir, []

    @contextmanager
    def close_then_protect(entries):
        with entries:
            yield entries
        (progress / ".maintainer-store.json").write_text(
            json.dumps({"contract": "unverifiable-synthetic-storage"}), encoding="utf-8")
        fired.append(True)
        if scan_error:
            raise OSError("synthetic directory close failure")

    def scan_directory(path):
        entries = scan(path)
        return close_then_protect(entries) if Path(path) == progress and not fired else entries

    failure = None
    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", scan_directory)
        try:
            run(node)
        except NodeExecutionError as exc:
            failure = exc
    assert fired == [True]
    assert failure is not None and "维护任务卷" in str(failure), str(failure)
    assert not (target / "events.jsonl").exists()
    assert not list(target.rglob("*-resume.json"))
    assert not list(target.rglob("*.onnx"))
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


def test_strict_temporal_scan_failure_preserves_protection_refusal(tmp_path, monkeypatch):
    test_strict_temporal_empty_progress_protection_refuses_before_training(tmp_path, monkeypatch, scan_error=True)


def test_strict_temporal_own_payload_close_prevents_further_reads(tmp_path, monkeypatch, digest_read=0):
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES

    context = completed(tmp_path)
    node = NodeExecutionRequest(request_id="strict-own-reentry", envelope=context.envelope, runtime=context.runtime)
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("*") if p.is_file()}
    progress = tmp_path / "checkpoints/in_progress"
    opener, fired, forbidden, digests = Path.open, [], [], []

    @contextmanager
    def payload_stream(stream):
        reads = []

        class ObservedStream:
            def read(self, size=-1):
                reads.append(size)
                return stream.read(size)

        with stream:
            yield ObservedStream()
        payload = MAX_ARTIFACT_BYTES + 1 in reads
        if reads and not payload:
            digests.append(True)
        selected = (not payload and len(digests) == digest_read) if digest_read else payload
        if selected and not fired:
            with opener(progress / ".maintainer-store.json", "x") as marker:
                json.dump({"contract": "unverifiable-synthetic-storage"}, marker)
            fired.append(stream.closed)

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if fired and path.parent == progress and path.suffix in {".json", ".pt"} and path.name != ".maintainer-store.json":
            forbidden.append(str(path))
        stream = opener(path, *args, **kwargs)
        return payload_stream(stream) if path.parent == progress and path.suffix == ".pt" and "r" in mode else stream

    failure = None
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_file)
        try:
            run(node)
        except NodeExecutionError as exc:
            failure = exc
    assert fired == [True]
    assert failure is not None and "维护任务卷" in str(failure), str(failure)
    assert not forbidden, forbidden
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


def test_strict_temporal_own_digest_close_prevents_further_reads(tmp_path, monkeypatch):
    test_strict_temporal_own_payload_close_prevents_further_reads(tmp_path, monkeypatch, digest_read=1)


def test_strict_temporal_own_final_digest_close_prevents_further_reads(tmp_path, monkeypatch):
    test_strict_temporal_own_payload_close_prevents_further_reads(tmp_path, monkeypatch, digest_read=2)
