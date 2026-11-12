"""Configuration-only admission must reject before preview/data/queue writes."""

import pytest

from dsnnml.service import anomaly_search_lifecycle as lifecycle
from dsnnml.service.job_manager import JobManager
from dsnnml.service.node_executor_policy import NodeExecutorPolicy
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_anomaly_search_authority import prepared


@pytest.mark.parametrize("mode", ["platform", "isolation", "manager", "inline", "component", "runner"])
def test_unsupported_runtime_rejected_before_submit_or_retry_side_effects(tmp_path, monkeypatch, mode):
    _, records = prepared(tmp_path)
    manager = JobManager(tmp_path)
    try:
        repo = manager._orders
        repo.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="test", idempotency_key=None)
        repo.upsert_run(records["root"]["run"])
        before = repo.get_run_with_order("root")
        monkeypatch.setattr(lifecycle.platform, "system", lambda: "Windows")
        if mode == "platform":
            monkeypatch.setattr(lifecycle.platform, "system", lambda: "Linux")
        elif mode == "isolation":
            manager._runner._enable_node_processes = False
        elif mode == "manager":
            manager._execution_mode = "process"
        elif mode == "inline":
            manager._runner._executor_policy = NodeExecutorPolicy(node_overrides={"detector": "inline"})
        elif mode == "component":
            manager._runner._executor_policy = NodeExecutorPolicy(process_components=frozenset())
        else:
            class UnverifiedRunner(DefaultJobRunner):
                pass
            manager._runner = UnverifiedRunner()
        def forbidden(*args, **kwargs):
            raise AssertionError("unsupported runtime must not reach preview or queue")
        monkeypatch.setattr(lifecycle, "reserve_anomaly_retry", forbidden)
        monkeypatch.setattr(manager._pool, "submit", forbidden)
        with pytest.raises(ValueError, match="supervision"):
            manager._submit_anomaly_search(records["root"]["order"], idempotency_key="blocked-new")
        with pytest.raises(ValueError, match="supervision"):
            manager._retry_anomaly_search("root", idempotency_key="blocked-retry")
        assert repo.get_run_with_order("root") == before
        assert manager._futures == {}
    finally:
        manager.shutdown()


def test_other_node_override_does_not_block_isolated_transformer(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        monkeypatch.setattr(lifecycle.platform, "system", lambda: "Windows")
        manager._runner._executor_policy = NodeExecutorPolicy(node_overrides={"unrelated": "inline"})
        lifecycle.require_runtime(manager, "detector")
        assert manager._futures == {}
    finally:
        manager.shutdown()
