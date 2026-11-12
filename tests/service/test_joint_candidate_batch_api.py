"""First-epoch Joint candidate progress through guarded public retry."""

from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_joint_candidate_api import case  # noqa: F401
from tests.service.test_joint_candidate_lifecycle import terminal
from tests.service.test_joint_parent import file_bytes
from tests.service.test_joint_snapshot import joint_case  # noqa: F401


def test_first_batch_public_retry_and_success_cleanup(case, monkeypatch):  # noqa: F811
    import dsnnml.service.joint_candidate_execution as module

    client, manager, body = case
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", module.execute_joint_candidate))
    manager._runner = DefaultJobRunner(node_runners=registry)
    body["joint_checkpoint_interval_batches"] = 1
    parent_before = file_bytes(manager._job_dir("parent"))
    original = RunCheckpointStore.save
    def fail(self, payload, **kwargs):
        original(self, payload, **kwargs)
        if kwargs.get("completed_batches") == 1:
            raise OSError("test joint first batch committed")
    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpointStore, "save", fail)
        response = client.post("/jobs/parent/candidates", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        failed = terminal(manager, source)
    assert failed["status"] == "failed" and "first batch committed" in failed["error"], failed
    before = file_bytes(manager._job_dir(source) / "checkpoints/in_progress")
    response = client.post(f"/jobs/{source}/retry/validate", json={})
    assert response.status_code == 200 and response.json()["eligible"], response.text
    response = client.post(f"/jobs/{source}/retry", json={})
    assert response.status_code == 202, response.text
    target = response.json()["job_id"]
    actual = terminal(manager, target)
    assert actual["status"] == "succeeded", actual.get("error")
    future = manager._futures.get(target)
    if future:
        future.result(timeout=10)
    for info in (actual["summary"], client.get(f"/jobs/{target}/card").json()["training"]):
        assert info["resumed_from_epoch"] == 0 and info["resumed_from_batch"] == 1
        assert info["resume_source_job_id"] == source and info["checkpoint_interval_batches"] == 1
    assert client.get(f"/jobs/{target}/model").status_code == 200
    assert not list((manager._job_dir(target) / "checkpoints/in_progress").glob("*-resume.json"))
    assert file_bytes(manager._job_dir(source) / "checkpoints/in_progress") == before
    assert file_bytes(manager._job_dir("parent")) == parent_before
