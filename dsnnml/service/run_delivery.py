"""Shared Run delivery contract finalization; terminal status belongs to JobManager."""

import json
from copy import deepcopy

from dsnnml.domain.delivery import delivery_capability_for_profile, evaluate_run_delivery


def finalize_run_delivery(ctx, profile, summary, initialization_policy):
    if ctx.cancellation_token is not None:
        ctx.cancellation_token.raise_if_requested("execution_complete")
    order = ctx.extra.get("production_order") or {}
    contract = {
        "contract_version": "1.0", "output_asset_count": 1,
        "execution_shape": profile.shape.value, "model_graph": profile.graph.to_dict(),
        "execution_plan": profile.plan.to_dict(), "initialization_policy": initialization_policy,
        "initialization_scope": "production_order" if initialization_policy in {"fresh", "import_onnx"} else "runtime_policy",
    }
    status = evaluate_run_delivery(delivery_capability_for_profile(profile),
        requested_format=order.get("requested_delivery_format"), model_path=ctx.model_path,
        bundle_path=ctx.job_dir / "bundle" / "reduction_bundle.zip", summary=summary)
    contract["delivery_capability"] = status
    if order.get("configuration_source") is not None:
        contract["configuration_source"] = order["configuration_source"]
    if ctx.extra.get("joint_restart") is not None:
        # Supplied only by the authoritative Joint lifecycle, never order input.
        contract["restart"] = deepcopy(ctx.extra["joint_restart"])
    summary["delivery_capability"] = status
    summary.update(contract)
    if ctx.card_path.exists():
        card = json.loads(ctx.card_path.read_text(encoding="utf-8"))
        card["model_contract"] = contract
        ctx.card_path.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
