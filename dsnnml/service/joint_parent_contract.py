"""Direct Joint parent ownership, recipe and completed-stage binding.

Pure checks shared by authority guards and isolated file readers. No ancestor
lookup, numerical loading or public admission; a caller still authenticates the
Run in SQLite. Candidate snapshots retain flat root-fit evidence themselves.
"""

from dsnnml.domain.joint_incremental import joint_parent_profile
from dsnnml.service.joint_candidate_runtime import joint_candidate_order_identity
from dsnnml.service.stage_manifest import stage_fingerprint

CONTRACT = "joint-candidate-lifecycle-v1"


def joint_parent_contract(run, order):
    """Return clean profile, optional inherited spec and expected candidate fp."""
    profile, spec = joint_parent_profile(order.get("recipe_snapshot"))
    if spec is None:
        return profile, None, None
    if (run.get("internal_execution_contract") != CONTRACT or run.get("status") != "succeeded"
            or run.get("order_id") != order.get("order_id") or run.get("device") != "cpu"
            or run.get("delivery_options") != order.get("delivery_options", {})
            or spec["parent_job_id"] == run.get("job_id")):
        raise ValueError("joint candidate parent must be a successful lifecycle-owned CPU Run")
    bound, artifact, digest, parameters = joint_candidate_order_identity(order)
    fingerprint = stage_fingerprint(bound, "JointTemporalField", inputs={"training_data": artifact},
        execution_parameters=parameters, config_digest=digest)
    return profile, spec, fingerprint
