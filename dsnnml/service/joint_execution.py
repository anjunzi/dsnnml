"""Fixed joint composite in the standard isolated node transport."""

from dsnnml.domain.joint_temporal import validate_joint_parameters
from dsnnml.service.temporal_field_execution import _cancel, _deliver, _directory


def execute_joint_temporal(context):
    from dsnnml.training.joint_temporal import data_parameters, fit_joint_temporal
    from dsnnml.training.temporal_field_artifact import save_temporal_field
    from dsnnml.training.temporal_field_data import load_temporal_field

    if context.component != "JointTemporalField" or context.runtime is None or set(context.inputs) != {"training_data"}:
        raise ValueError("invalid joint temporal node contract")
    if "incremental" in context.parameters or "joint_candidate" in context.runtime.metadata:
        # Both the pinned recipe and service-owned candidate runtime are required
        # by the adapter. A missing half must never fall back to fresh training.
        from dsnnml.service.joint_candidate_execution import execute_joint_candidate

        return execute_joint_candidate(context)
    validate_joint_parameters(context.parameters)
    source = context.inputs["training_data"]
    if not source.checksum or source.format not in {"npz", "application/x-npz"}:
        raise ValueError("joint source requires checksum-pinned NPZ")
    if source.metadata.get("contract_id", "same-grid-temporal-v1") != "same-grid-temporal-v1":
        raise ValueError("joint source requires same-grid-temporal-v1")
    source.validate()
    def check(point):
        _cancel(context, point)
    data = load_temporal_field(source.local_path(), **data_parameters(context.parameters), check=lambda: check("joint_read_data"))
    progress = None
    if "joint_training_id" in context.runtime.metadata:
        from dsnnml.service.joint_training import train_joint

        fit, progress = train_joint(context, data, check)
    else:
        if context.parameters.get("checkpoint_interval_batches", 0):
            raise ValueError("joint batch training requires service-owned persistence")
        fit = fit_joint_temporal(data, context.parameters, device=context.runtime.device, check=check)
    directory = _directory(context)
    checkpoint = directory / "joint.pt"
    save_temporal_field(fit, checkpoint, node_id=context.node_id,
        execution_fingerprint=context.execution_fingerprint, data=data)
    result = _deliver(context, data, fit, directory, ordinary_progress=progress)
    result.artifacts["checkpoint"] = str(checkpoint)
    result.output_artifacts["predictions"] = result.output_artifacts.pop("reconstructed_field")
    result.output_artifacts["predictions"].metadata["execution_shape"] = "joint_temporal_v1"
    return result
