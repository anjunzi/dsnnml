"""Real minimal new CPU delivery fixture; preview itself never trains."""

from tests.service.test_cnn_temporal_semantics_source_authority_api import live_chain as live_chain
from tests.service.test_cnn_temporal_source import files
from tests.service.test_run_references import dump


def test_real_delivery_and_source_retention_are_readonly(live_chain):
    client, root, source, data = live_chain
    repository = client.app.state.manager._orders
    before = files(root), files(source), files(data), dump(repository)
    references = client.get(f"/jobs/{source.name}/references")
    assert references.status_code == 200, references.text
    report = references.json()
    assert report["status"] == "scanned", report
    assert any(row["owner_job_id"] == root.name and row["owner_status"] == "succeeded"
               for row in report["references"])
    response = client.post(f"/jobs/{root.name}/cnn-temporal-cleanup/preview")
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["checks"]["artifacts_status"] == "files_verified", preview
    assert preview["checks"]["references_status"] == "scanned", preview
    assert preview["retention_plan"]["target_status"] == "succeeded"
    assert all(group["decision"] == "retain" for group in preview["retention_plan"]["groups"])
    assert not preview["cleanup_allowed"] and not preview["execution_supported"]
    assert not preview["observations_atomic"] and preview["estimated_reclaimable_bytes"] is None
    assert (files(root), files(source), files(data), dump(repository)) == before
