"""Internal new-data checks to compose inside the timed SAC numerical worker."""

import hashlib

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.sac_candidate_request import resolve_sac_candidate_request
from dsnnml.domain.sac_semantics import validate_control_semantics
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.sac_candidate_parent_contract import parent_training_parameters


def inspect_sac_candidate_data(order, parent_observation, request):
    """Compare verified local bytes to direct parent; no training or admission.

    Caller must surround this with parent authority/numerical revalidation.
    Numeric split separation is not physical provenance or whole-lineage proof.
    """
    from dsnnml.training.sac_offline import load_control_environment_bytes

    if (parent_observation.get("numerical_status") != "verified"
            or parent_observation.get("order_id") != order.get("order_id")):
        raise ValueError("SAC candidate data requires a verified owned parent observation")
    node = order["recipe_snapshot"]["nodes"][0]
    parameters, candidate = resolve_sac_candidate_request(request, parent_training_parameters(order))
    parent = ArtifactRef.from_value(order["data_bindings"][node["node_id"] + ".environment"])
    datasets, semantics, hashes = [], [], []
    for artifact in (parent, candidate):
        path = artifact.local_path(verify_checksum=False)
        if path is None:
            raise ValueError("SAC environments must be locally materialized")
        content = _read_file(path, 16 * 1024 * 1024,
                             missing_code="SAC_CANDIDATE_DATA_MISSING")
        digest = hashlib.sha256(content).hexdigest()
        if artifact.checksum != "sha256:" + digest:
            raise ValueError("SAC candidate/parent environment checksum mismatch")
        environment = load_control_environment_bytes(content)
        semantics.append(validate_control_semantics(artifact.metadata["control_semantics"],
            environment["A"].shape[0], environment["B"].shape[1]))
        datasets.append(environment)
        hashes.append(digest)
    if (hashes[0] != parent_observation["environment_sha256"]
            or semantics[0]["sha256"] != parent_observation["control_semantics_sha256"]
            or semantics[0] != semantics[1]):
        raise ValueError("SAC parent changed or candidate control semantics differ")
    old, new = datasets
    if any(not np.array_equal(old[name], new[name]) for name in ("A", "B")):
        raise ValueError("SAC candidate dynamics must remain frozen")
    old_rows = {tuple(row.tolist()) for split in ("train", "validation", "test")
                for row in old[split + "_initial_states"]}
    if any(tuple(row.tolist()) in old_rows for split in ("train", "validation", "test")
           for row in new[split + "_initial_states"]):
        raise ValueError("SAC candidate initial states overlap direct parent")
    return {"data_status": "verified", "submission_status": "not_available", "parameters": parameters,
            "candidate_environment_sha256": hashes[1], "control_semantics_sha256": semantics[1]["sha256"],
            "split_rows": {split: len(new[split + "_initial_states"]) for split in ("train", "validation", "test")}}
