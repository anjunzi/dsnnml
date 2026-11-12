"""One update-plan seam for CNN preview, parameter freezing, BN and recovery."""

from dsnnml.domain.cnn_update import cnn_update_modules, validate_cnn_update_policy


def cnn_update_plan(model, parameters):
    """Describe exact parameters/buffers; no tensor reads, mutation or RNG use."""
    raw = parameters.get("incremental", {}).get("update_policy")
    if raw is None:
        return None
    policy = validate_cnn_update_policy(raw, parameters)
    modules = cnn_update_modules(parameters)
    selected = (list(modules) if policy["mode"] == "all" else
                ["head"] if policy["mode"] == "head_only" else policy["modules"])
    paths = [path for name in selected for path in modules[name]]

    def selected_name(name):
        return any(name.startswith(path + ".") for path in paths)

    trainable, frozen, updated, fixed = [], [], [], []
    count = 0
    for name, parameter in model.named_parameters():
        (trainable if selected_name(name) else frozen).append(name)
        if selected_name(name):
            count += parameter.numel()
    for name, _ in model.named_buffers():
        (updated if policy["batch_norm_statistics"] == "update_selected" and selected_name(name) else fixed).append(name)
    if not trainable:
        raise ValueError("CNN update selection has no trainable parameters")
    return {"schema_version": "1.0", "policy": policy, "available_modules": modules,
            "selected_modules": [name for name in modules if name in selected],
            "trainable_parameter_names": trainable, "frozen_parameter_names": frozen,
            "updated_buffer_names": updated, "frozen_buffer_names": fixed,
            "trainable_parameter_count": count,
            "batch_counter_policy": "reset_updated_to_zero_preserve_frozen",
            "frozen_head_dropout": "disabled", "optimizer": "new_Adam_selected_parameters"}


def apply_cnn_update_plan(model, plan):
    if plan is not None:
        selected = set(plan["trainable_parameter_names"])
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in selected)


def cnn_training_mode(model, plan):
    """Reapply after each validation eval: gradients and BN statistics are separate."""
    import torch.nn as nn

    model.train()
    if plan is None:
        return
    if "head" not in plan["selected_modules"]:
        model.head.eval()  # A frozen hidden head must not resample Dropout masks.
    updated = set(plan["updated_buffer_names"])
    for name, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) and name + ".running_mean" not in updated:
            module.eval()  # Does not disable gradients for selected affine weights.
