"""A rejected success write must never escape through in-memory status reads."""

from threading import Event

from dsnnml.service.job_manager import JobManager


def test_rejected_success_is_not_visible_during_failure_cleanup(tmp_path, monkeypatch):
    cleanup_entered = Event()
    release_cleanup = Event()
    manager = JobManager(tmp_path, runner=lambda context: {})
    original = manager._orders.upsert_run

    def persist(info):
        if info["status"] == "succeeded":
            raise OSError("injected success persistence failure")
        return original(info)

    def cleanup(*args, **kwargs):
        cleanup_entered.set()
        assert release_cleanup.wait(10), "test did not release failure cleanup"

    monkeypatch.setattr(manager._orders, "upsert_run", persist)
    monkeypatch.setattr(manager, "_close_control_unreserved", cleanup)
    summary = {"history": [{"episode": 1}], "updates": 2}
    monkeypatch.setattr(manager, "_apply_acceptance", lambda **kwargs: (summary, {"status": "not_requested"}))
    order = {"order_id": "visibility-order", "name": "Visibility check", "recipe_snapshot": {
        "graph_id": "visibility-pod", "name": "POD", "nodes": [{
            "node_id": "pod", "component": "PODReducer", "kind": "reduction",
            "input_ports": ["snapshots"],
        }], "output_node": "pod",
    }}
    try:
        run, _, _ = manager.submit_production_order(order=order)
        identifier = run["job_id"]
        assert cleanup_entered.wait(10), "worker did not reach injected persistence failure"
        assert manager._orders.get_run(identifier)["status"] == "running"
        assert manager.get(identifier)["status"] != "succeeded"
        assert next(item for item in manager.list() if item["job_id"] == identifier)["status"] != "succeeded"
    finally:
        release_cleanup.set()
        manager.shutdown()
    final = manager.get(identifier)
    assert final["status"] == "failed"
    assert "injected success persistence failure" in final["error"]
    assert final["summary"] == summary
    assert manager._orders.get_run(identifier)["summary"] == summary
