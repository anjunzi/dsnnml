"""Private temporary registry; one real fixed-policy probe, otherwise fault injection."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import cnn_control_registry as registry
from dsnnml.service.cnn_control_plan import plan_cnn_control, read_control_plan
from tests.service.test_cnn_control_preview import source


def report(raw, plan, **kwargs):
    return {"contract": "cnn-control-synthetic-probe-v1", "plan_sha256": plan.sha256,
        "policy_sha256": hashlib.sha256(raw).hexdigest(), "request_sha256": "a" * 64,
        "qualified": False, "training_ready": False, "observation_kind": "synthetic_first_boundary",
        "proposed_lr": .02}


def changed(plan, *, raw=None, qualification=None, budget=None):
    value = read_control_plan(plan)
    ref = value["policy_reference"]
    if raw is not None:
        ref["policy_sha256"] = hashlib.sha256(raw).hexdigest()
    if qualification:
        ref["qualification_version"] = qualification
    context = SimpleNamespace(component="CNNFieldEncoder", parameters=value["parameters"],
                              runtime=SimpleNamespace(device="cpu", metadata={}))
    config = {key: value["initial"][key] for key in ("warmup", "interval", "minimum", "maximum", "fallback")}
    return plan_cnn_control(context, config, ref, budget_id=budget or value["budget_id"])


@pytest.mark.skipif(os.name != "nt", reason="actual owned Windows policy preview")
def test_real_probe_registration_reopen_and_readonly_replay(tmp_path, monkeypatch):
    raw, plan = source()
    store = registry.CNNControlRegistry(tmp_path / "registry")
    result = store.register(raw, plan)
    assert result["policy_bytes"] == raw
    assert result["qualified"] is False and result["training_ready"] is False
    original = {str(p): p.read_bytes() for p in store.root.rglob("*") if p.is_file()}
    monkeypatch.setattr(registry, "preview_cnn_control_policy", lambda *a, **k: pytest.fail("replay must not rewrite"))
    reopened = registry.CNNControlRegistry(store.root)
    assert reopened.register(raw, plan) == result
    # A budget or qualification lookup version is not a change to policy bytes.
    assert reopened.inspect(changed(plan, qualification="2", budget="other")) == result
    assert original == {str(p): p.read_bytes() for p in store.root.rglob("*") if p.is_file()}
    assert len(list(store.root.glob("ctrl-*"))) == 1
    assert not (store.root / ".preview-owner/active.json").exists()
    assert len(list((store.root / ".preview-owner").glob("*.exit.json"))) == 1


@pytest.mark.parametrize("damage", ["bytes", "partial", "qualified", "extra", "size", "report", "plan"])
def test_tamper_rejected_without_repair(tmp_path, monkeypatch, damage):
    monkeypatch.setattr(registry, "preview_cnn_control_policy", report)
    raw, plan = source()
    store = registry.CNNControlRegistry(tmp_path)
    result = store.register(raw, plan)
    directory = tmp_path / result["registration_id"]
    target = directory / "record.json"
    record = json.loads(target.read_bytes())
    if damage == "bytes":
        (directory / "policy.onnx").write_bytes(b"changed")
    elif damage == "partial":
        target.write_bytes(b"{")
    else:
        if damage == "qualified":
            record["qualified"] = True
        elif damage == "extra":
            record["approved"] = True
        elif damage == "size":
            record["policy_size"] = True
        elif damage == "report":
            record["probe"]["training_ready"] = True
        else:
            record["source_plan_sha256"] = "b" * 64
        target.write_text(json.dumps(record))
    before = {str(p): p.read_bytes() for p in directory.iterdir()}
    with pytest.raises((ValueError, OSError)):
        store.inspect(plan)
    assert before == {str(p): p.read_bytes() for p in directory.iterdir()}


@pytest.mark.parametrize("fault", ["probe", "cancel", "write", "rename"])
def test_failed_registration_never_publishes_entry(tmp_path, monkeypatch, fault):
    raw, plan = source()
    token = CancellationToken()
    def probe(*args, **kwargs):
        if fault == "probe":
            raise ValueError("injected probe")
        if fault == "cancel":
            token.request("before publication")
        return report(*args, **kwargs)
    monkeypatch.setattr(registry, "preview_cnn_control_policy", probe)
    def fail(*args, **kwargs):
        raise OSError("injected IO")
    if fault == "write":
        monkeypatch.setattr(registry.os, "fsync", fail)
    elif fault == "rename":
        monkeypatch.setattr(registry.os, "rename", fail)
    store = registry.CNNControlRegistry(tmp_path)
    with pytest.raises((ValueError, OSError, CancellationRequested)):
        store.register(raw, plan, cancellation_token=token)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("conflict", [False, True])
def test_concurrent_publication_is_idempotent_or_conflicts(tmp_path, monkeypatch, conflict):
    raw, plan = source()
    second = raw + b"different" if conflict else raw
    other_plan = changed(plan, raw=second)
    barrier = Barrier(2)
    def probe(*args, **kwargs):
        barrier.wait(timeout=5)
        return report(*args, **kwargs)
    monkeypatch.setattr(registry, "preview_cnn_control_policy", probe)
    def register(data, proposal):
        try:
            return registry.CNNControlRegistry(tmp_path).register(data, proposal)
        except registry.ControlRegistryError as error:
            return error.code
    with ThreadPoolExecutor(max_workers=2) as executor:
        left = executor.submit(register, raw, plan)
        right = executor.submit(register, second, other_plan)
        results = [left.result(), right.result()]
    entries = list(tmp_path.iterdir())
    assert len(entries) == 1 and entries[0].name.startswith("ctrl-")
    if conflict:
        assert results.count("registry_version_conflict") == 1
        winner = next(item for item in results if isinstance(item, dict))
        assert winner["policy_bytes"] in (raw, second)
    else:
        assert results[0] == results[1]


def test_replacement_during_read_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "preview_cnn_control_policy", report)
    raw, plan = source()
    store = registry.CNNControlRegistry(tmp_path)
    item = store.register(raw, plan)
    path = tmp_path / item["registration_id"] / "policy.onnx"
    original_read = registry._read
    def mutate(file, limit):
        value = original_read(file, limit)
        if file.name == "policy.onnx" and value == raw:
            path.write_bytes(b"changed")
        return value
    monkeypatch.setattr(registry, "_read", mutate)
    with pytest.raises(registry.ControlRegistryError, match="changed_during_read"):
        store.inspect(plan)
