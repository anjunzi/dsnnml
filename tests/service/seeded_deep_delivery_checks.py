"""Negative HTTP checks on owned synthetic lineage fixtures only."""

import json

from dsnnml._paths import io_path
from tests.service.test_cnn_progress_inspection import _files


def assert_ancestor_tampering_rejected(client, repository, root, parent, ancestors):
    """Restore exact fixture bytes after each refusal, never repair evidence."""
    run_ids = list(ancestors)
    assert len(run_ids) >= 5
    manifest = next(io_path(root / "run" / "tpe").rglob("*-resume.json"))
    checkpoint = manifest.parent / json.loads(manifest.read_bytes())["checkpoint_file"]
    # A distant numerical ancestor, an intermediate import bill and the direct
    # parent's immutable closure must all remain binding at greater depth.
    paths = [checkpoint, root / run_ids[1] / "seeded-tpe-delivery-recovery.json"]
    closures = list(io_path(root / parent).glob("*failure-completion/entry.json"))
    assert len(closures) == 1
    paths.extend(closures)
    records = repository.list_runs()
    directories = {path.name for path in root.iterdir() if path.is_dir()}
    for path in paths:
        path = io_path(path)
        original = path.read_bytes()
        if path.suffix == ".pt":
            changed = original + b"deep-ancestor-tamper"
        else:
            document = json.loads(original)
            if path.name == "seeded-tpe-delivery-recovery.json":
                document["terminal"]["charged_seconds"] += 1
            else:
                document["error"] = "deep-closure-tamper"
            changed = json.dumps(document).encode("utf-8")
        try:
            path.write_bytes(changed)
            response = client.post("/cnn/tpe/seeded/jobs/" + parent + "/retry",
                                   json={"idempotency_key": "delivery"})
            assert response.status_code == 422, (str(path), response.text)
            assert path.read_bytes() == changed
            assert repository.list_runs() == records
            assert {item.name for item in root.iterdir() if item.is_dir()} == directories
        finally:
            path.write_bytes(original)
        for run_id, snapshot in ancestors.items():
            assert _files(root / run_id) == snapshot
