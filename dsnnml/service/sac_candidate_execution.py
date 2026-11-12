"""Internal candidate fit adapter behind the dedicated admission/node lifecycle.

The lifecycle must authenticate the child Run/order before invoking this
adapter. Here the direct parent is authenticated and pinned, not the caller.
"""

from copy import deepcopy
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.sac_candidate_request import candidate_request_parameters
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.sac_candidate_data import inspect_sac_candidate_data
from dsnnml.service.sac_candidate_order import (
    CHECKS,
    CONTRACT,
    _digest,
    prepare_sac_candidate_order,
)
from dsnnml.service.sac_parent_authority import inspect_sac_parent_files
from dsnnml.service.sac_parent_numerical import inspect_sac_parent_numerical, load_sac_parent_source
from dsnnml.service.sac_runtime_preview import validate_sac_runtime


def fit_sac_candidate_order(repository, jobs_root, order, *, check=lambda point: None,
                            resume=None, on_episode=None, on_resume=None, on_selected_weights=None,
                            checkpoint_interval_steps=0, on_step=None):
    """Authenticate direct parent/data before fitting and again before return.

    No order registration, artifact publication or checkpoint discovery. Caller
    supplies owned candidate progress/callbacks; the kernel validates resume
    identity and restores child state without reinstalling the parent weights.
    """
    import hashlib

    import numpy as np
    import torch

    from dsnnml.training.sac_offline import fit_sac, load_control_environment_bytes

    order = deepcopy(order)
    check("sac_candidate_parent_prepare")
    node = order["recipe_snapshot"]["nodes"][0]
    parameters = deepcopy(node["parameters"])
    spec = parameters.pop("incremental")
    if (not isinstance(spec, dict) or spec.get("contract") != CONTRACT
            or set(spec) != {"contract", "parent_job_id", "parent_order_id", "parent_order_sha256",
                             "observed_hashes", "runtime", "request_sha256"}):
        raise ValueError("invalid SAC candidate execution specification")
    parent_id = spec["parent_job_id"]
    observed = inspect_sac_parent_files(repository, jobs_root, parent_id)
    parent = deepcopy(repository.get_run_with_order(parent_id))
    if (parent["order"]["order_id"] != spec["parent_order_id"]
            or _digest(parent["order"]) != spec["parent_order_sha256"]):
        raise ValueError("SAC parent order differs from pinned identity")
    root = Path(jobs_root).absolute() / parent_id
    numerical = inspect_sac_parent_numerical(root, parent["order"], observed)
    request = {"schema_version": "1.0", "environment": order["data_bindings"][node["node_id"] + ".environment"],
               "parameters": candidate_request_parameters(parameters)}
    data = inspect_sac_candidate_data(parent["order"], {**observed, **numerical}, request)
    hashes = {**observed["artifact_sha256"], "environment": numerical["environment_sha256"],
        "selected_content": numerical["selected_content_sha256"], "control_semantics": numerical["control_semantics_sha256"],
        "candidate_environment": data["candidate_environment_sha256"]}
    current = dict(device="cpu", torch_version=str(torch.__version__), numpy_version=np.__version__,
                   torch_threads=torch.get_num_threads())
    validate_sac_runtime(numerical["parent_runtime"], current)
    validate_sac_runtime(spec["runtime"], current)
    if hashes != spec["observed_hashes"] or _digest(request) != spec["request_sha256"]:
        raise ValueError("SAC pinned request or artifacts differ")
    # Reconstruct every order field; only the allocated child ID differs from
    # this private reconstruction key. No arbitrary recipe/metadata overrides.
    report = dict(job_id=parent_id, eligible=True, issues=[], submission_status="not_available",
        check_scope="candidate_files_and_configuration", checked=sorted(CHECKS), observed_hashes=hashes)
    expected = prepare_sac_candidate_order(parent, request, report, current, idempotency_key="execution-reconstruction")["order"]
    expected["order_id"] = order["order_id"]
    if expected != order or order["order_id"] == parent["order"]["order_id"]:
        raise ValueError("SAC candidate order differs from frozen configuration")
    source = load_sac_parent_source(root, parent["order"], observed)
    artifact = ArtifactRef.from_value(request["environment"])
    content = _read_file(artifact.local_path(verify_checksum=False), 16 * 1024 * 1024,
                         missing_code="SAC_CANDIDATE_DATA_MISSING")
    if hashlib.sha256(content).hexdigest() != hashes["candidate_environment"]:
        raise ValueError("SAC candidate data changed before execution")
    environment = load_control_environment_bytes(content)

    def recheck():
        check("sac_candidate_authority_recheck")
        if (repository.get_run_with_order(parent_id) != parent
                or inspect_sac_parent_files(repository, jobs_root, parent_id) != observed):
            raise ValueError("SAC parent changed during candidate execution")

    recheck()
    policy, report = fit_sac(environment, parameters, device="cpu", training_id=order["order_id"], candidate=source,
        check=check, resume=resume, on_episode=on_episode, on_resume=on_resume, on_selected_weights=on_selected_weights,
        checkpoint_interval_steps=checkpoint_interval_steps, on_step=on_step)
    recheck()
    return policy, report
