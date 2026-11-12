"""Drift-specific assertions reused in the one-epoch reviewed candidate chain."""

import copy

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef


def attach_drift(body, arrays, parameters, root):
    for role in ("observations", "labels"):
        old = body["observation"][role]
        ref = ArtifactRef.from_value(old)
        path = ref.local_path()
        with np.load(path) as archive:
            values = {k: archive[k] for k in archive.files}
        values["times_seconds"] = np.array([2., 3.])
        np.savez(path, **values)
        body["observation"][role] = ArtifactRef.from_local_file(ref.artifact_id, path,
            kind="dataset", format="npz", version=ref.version, metadata=ref.metadata).to_dict()
    refs = {}
    obs = body["observation"]["observations"]["metadata"]
    with np.load(ArtifactRef.from_value(body["cnn_inputs"]).local_path()) as data:
        current_grids = data["grids"]
    for role, offset, ids, window in (("reference", 0, ["parenttrain0", "parenttrain1"], "old-window"),
                                   ("current", 2, obs["sample_ids"], obs["window_id"])):
        path = root / ("drift-" + role + ".npz")
        grids = arrays["train_grids"][:2] if role == "reference" else current_grids
        np.savez(path, inputs=grids[:, 0, 0, 0].astype(np.float64).reshape(2, 1),
            times_seconds=np.array([offset, offset + 1]))
        refs[role] = ArtifactRef.from_local_file("drift-" + role, path, kind="dataset", format="npz", version="v1",
            metadata={"contract_id": "online-input-drift-window-v1", "window_id": window,
                "sample_ids": list(ids), "sample_namespace": "synthetic-fixture",
                "features": [{"name": "point", "unit": "1"}],
                **{k: obs[k] for k in ("coordinate_frame", "time_origin", "time_unit")}}).to_dict()
    body["input_drift"] = {"drift": dict(refs, thresholds=[.5], minimum_samples=2),
        "inputs": copy.deepcopy(body["cnn_inputs"]),
        "feature_mapping": [{"feature_name": "point", "channel": parameters["input_variables"][0], "spatial_index": [0, 0]}]}


def assert_drift_refusals(client, parent, url, submit, root, monkeypatch):
    from dsnnml.service import online_candidate_admission as module

    insufficient = copy.deepcopy(submit)
    insufficient["review"]["input_drift"]["drift"]["minimum_samples"] = 3
    review = client.post(f"/online-observations/parents/{parent}/candidate-review", json=insufficient["review"])
    assert review.status_code == 200, review.text
    assert review.json()["status"] == "insufficient_drift_evidence"
    insufficient["expected_review_sha256"] = review.json()["review_identity_sha256"]
    response = client.post(url, json=insufficient)
    assert response.status_code == 409 and response.json()["error"]["code"] == "ONLINE_CANDIDATE_REVIEW_INCOMPLETE"
    original_prepare = module.prepare_reviewed_candidate
    for role in ("reference", "current"):
        path = root / ("drift-" + role + ".npz")
        original = path.read_bytes()
        def replace_after_review(*args):
            result = original_prepare(*args)
            path.write_bytes(b"changed between fresh review and creation")
            return result
        try:
            with monkeypatch.context() as patch:
                patch.setattr(module, "prepare_reviewed_candidate", replace_after_review)
                response = client.post(url, json=submit)
            assert response.status_code == 409, response.text
            assert response.json()["error"]["code"] == "ONLINE_REVIEWED_DATA_CHANGED"
            assert len(client.get("/jobs").json()["jobs"]) == 1
        finally:
            path.write_bytes(original)
