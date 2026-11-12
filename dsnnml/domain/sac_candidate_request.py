"""Strict internal SAC candidate request; not a public submission contract yet."""

import re
from copy import deepcopy
from urllib.parse import urlparse

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.sac_contract import sac_parameters

ADJUSTABLE = {"episodes", "horizon", "batch_size", "lr", "seed"}


def candidate_request_parameters(parameters):
    return {key: parameters[key] for key in ADJUSTABLE | {"checkpoint_interval_steps"} if key in parameters}


def resolve_sac_candidate_request(raw, parent_parameters):
    """Require explicit new budgets; architecture/gamma/tau come only from parent.

    Parent identity is selected by the service, never a path/context in this body.
    Does not read data, probe devices, reserve an order or grant eligibility.
    """
    if (not isinstance(raw, dict) or set(raw) != {"schema_version", "environment", "parameters"}
            or raw["schema_version"] != "1.0" or not isinstance(raw["parameters"], dict)
            or ADJUSTABLE - set(raw["parameters"])
            or set(raw["parameters"]) - ADJUSTABLE - {"checkpoint_interval_steps"}):
        raise ValueError("SAC candidate requires explicit episodes/horizon/batch_size/lr/seed")
    parent = sac_parameters(parent_parameters)
    requested = deepcopy(raw["parameters"])
    if requested.get("checkpoint_interval_steps") is None:
        requested.pop("checkpoint_interval_steps", None)
    parameters = sac_parameters({**parent, **requested})
    source = raw["environment"]
    if not isinstance(source, dict) or set(source) - {
            "artifact_id", "uri", "kind", "format", "checksum", "version", "metadata"}:
        raise ValueError("SAC candidate requires an explicit ArtifactRef")
    artifact = ArtifactRef.from_value(source)
    if (artifact.kind != "dataset" or artifact.format not in {"npz", "application/x-npz"}
            or not artifact.checksum or artifact.metadata.get("contract_id") != "offline-control-v1"
            or not isinstance(artifact.metadata.get("control_semantics"), dict)):
        raise ValueError("SAC candidate requires pinned offline-control-v1 with control semantics")
    if not re.match(r"^[A-Za-z]:[\\/]", artifact.uri):
        parsed = urlparse(artifact.uri)
        if parsed.scheme not in ("", "file"):
            raise ValueError("SAC candidate requires a locally materialized environment")
    return deepcopy(parameters), artifact
