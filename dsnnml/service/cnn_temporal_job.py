"""Controlled CNN/LSTM JobContext adapter used by the production runner.

Reuse public Run delivery contracts without changing status,
performing acceptance, or deleting recovery checkpoints. Caller serializes an
owned workspace; direct retry sources are explicit and never searched globally.
"""

import json
import os
import tempfile
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactBindingSet
from dsnnml.domain.delivery import delivery_capability_for_profile, validate_delivery_request
from dsnnml.domain.execution import (
    ExecutionShape,
    GraphExecutionProfile,
)
from dsnnml.domain.initialization import validate_initialization
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.cnn_temporal_delivery import _read
from dsnnml.service.cnn_temporal_execution import _canonical_recipe, run_cnn_temporal_graph
from dsnnml.service.compute_device import is_resolved_training_device
from dsnnml.service.run_delivery import finalize_run_delivery


def run_cnn_temporal_job(ctx, *, backend=None):
    """Run a pinned recipe and write a separate mutable standard root card.

    A missing/corrupt explicitly requested recovery point is an error, including
    failure before the first checkpoint. Automatic fresh retry is not granted.
    Nondefault delivery transformations are rejected rather than silently ignored.
    """
    ctx.extra.pop("_cnn_temporal_inference_metadata_receipt", None)
    if ctx.cancellation_token is not None:
        ctx.cancellation_token.raise_if_requested("runner_start")
    root = Path(ctx.job_dir).absolute()
    if root.resolve() != root or not root.is_dir() or root.name != ctx.job_id:
        raise ValueError("CNN temporal Run requires an existing owned matching workspace")
    for path, expected in ((ctx.card_path, root / "card.json"),
                           (ctx.model_path, root / "onnx/blackbox_step.onnx"),
                           (ctx.events_path, root / "events.jsonl")):
        if path is None or Path(path).absolute() != expected or expected.resolve() != expected:
            raise ValueError("CNN temporal Run requires canonical unredirected artifact paths")
    if not is_resolved_training_device(ctx.device) or any(ctx.delivery_options.values()):
        raise ValueError("CNN temporal Run requires a resolved device and no optional delivery transformations")
    order = ctx.extra.get("production_order") or {}
    recipe = _canonical_recipe(order.get("recipe_snapshot"))
    if recipe != _canonical_recipe(ctx.extra.get("model_graph")):
        raise ValueError("CNN temporal context and order recipes differ")
    graph = ModelGraph.from_dict(recipe)
    profile = GraphExecutionProfile(ExecutionShape.CNN_TEMPORAL, graph, ExecutionPlanner.build(graph))
    policy = validate_initialization(profile, order)
    validate_delivery_request(delivery_capability_for_profile(profile), order.get("requested_delivery_format"))
    bindings = ArtifactBindingSet.from_raw(graph, order.get("data_bindings") or {})
    key = recipe["nodes"][0]["node_id"] + ".training_data"
    if set(bindings.bindings) != {key}:
        raise ValueError("CNN temporal Run requires exactly the CNN training_data binding")
    sources = ctx.extra.get("run_resume_sources") or []
    if not isinstance(sources, (list, tuple)) or len(sources) > 1:
        raise ValueError("CNN temporal Run accepts one explicit direct retry source")
    resume_id = None
    if sources:
        source = sources[0]
        if not isinstance(source, (list, tuple)) or len(source) != 2:
            raise ValueError("invalid CNN temporal retry source")
        resume_id, path = source
        if (not isinstance(resume_id, str) or not resume_id or Path(resume_id).name != resume_id
                or resume_id in {".", "..", ctx.job_id}
                or Path(path).absolute() != root.parent / resume_id
                or Path(path).resolve() != Path(path).absolute()):
            raise ValueError("CNN temporal retry must name a direct sibling workspace")
    outcome = run_cnn_temporal_graph(root, recipe, bindings.bindings[key].to_dict(),
        resume_source_run_id=resume_id, cancellation_token=ctx.cancellation_token, backend=backend,
        fresh_order_id=order["order_id"] if policy == "fresh" else None,
        ordinary_launch_token=ctx.extra.get("ordinary_launch_token"),
        production_order=order if policy == "fresh" else None, device=ctx.device)
    result = outcome.output_result
    if not result.cache_hit and "inference_metadata" in result.outputs:
        ctx.extra["_cnn_temporal_inference_metadata_receipt"] = dict(result.outputs["inference_metadata"])
    if ctx.cancellation_token is not None:
        ctx.cancellation_token.raise_if_requested("cnn_temporal_before_root_card")
    # The immutable registered base card must never receive acceptance/Run edits.
    base = _read(Path(result.artifacts["base_card"]), 2 * 1024 * 1024)
    card = json.loads(base)
    if (card["job_id"] != ctx.job_id or card["training"]["device"] != ctx.device
            or Path(result.artifacts["model"]) != Path(ctx.model_path)):
        raise ValueError("registered CNN temporal artifacts differ from Run context")
    if ctx.card_path.exists():
        current = json.loads(_read(ctx.card_path, 4 * 1024 * 1024))
        if not isinstance(current, dict) or any(current.get(key) != value for key, value in card.items()):
            raise ValueError("existing root card conflicts with registered CNN temporal model")
    fd, name = tempfile.mkstemp(prefix=".cnn-run-card-", dir=root)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(base)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, ctx.card_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return finalize_run_delivery(ctx, profile, dict(result.outputs["summary"]), policy)
