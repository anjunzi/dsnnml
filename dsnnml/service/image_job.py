"""Admission and isolated dispatch for the tightly scoped image benchmark order."""

import hashlib
import io
import json
import os
import sys
from functools import partial

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.execution import ExecutionShape
from dsnnml.domain.image_classification import COMPONENT, DATA_CONTRACT
from dsnnml.service.compute_device import is_resolved_training_device

MAX_MODEL_BYTES = 64 * 1024 * 1024


def validate_image_order(profile, order, device, options, *, check_bytes=False):
    if profile.shape is not ExecutionShape.IMAGE_CLASSIFICATION:
        return
    if sys.platform != "linux" or not is_resolved_training_device(device):
        raise ValueError("image classification requires Linux and a resolved CPU or CUDA device")
    if (order.get("initialization_policy") != "fresh" or order.get("requested_delivery_format") != "onnx"
            or set(order).intersection({"initialization_source", "s3_input_binding", "training_control"})
            or ("configuration_source" in order and
                (not isinstance(order["configuration_source"], dict)
                 or order["configuration_source"].get("kind") != "configuration_only"))
            or order.get("acceptance_criteria") or any(options.values())):
        raise ValueError("image classification requires a new fresh local ONNX order without delivery overrides or acceptance criteria")
    binding = profile.graph.nodes[0].node_id + ".training_data"
    bindings = order["data_bindings"]
    if set(bindings) != {binding}:
        raise ValueError("image classification requires exactly one training_data binding")
    artifact = ArtifactRef.from_value(bindings[binding])
    # The shared bounded reader owns hashing; do not stream the file here first.
    if artifact.metadata.get("contract_id") != DATA_CONTRACT or artifact.local_path(verify_checksum=False) is None:
        raise ValueError("image classification requires local cifar100-train-subset-v1 input")
    if check_bytes:
        from dsnnml.service.dataset_validation import validate_dataset_artifact

        report = validate_dataset_artifact(DATA_CONTRACT, bindings[binding])
        if not report.valid:
            raise ValueError("image input validation failed: " + report.findings[0].message)


def run_image_job(context, profile):
    from dsnnml.service.image_execution import build_image_worker_registry
    from dsnnml.service.node_execution_backend import NodeProcessExecutionBackend
    from dsnnml.service.node_runner import (
        NodeExecutionEnvelope,
        NodeExecutionRequest,
        NodeRuntimeResources,
    )
    from dsnnml.service.node_worker import NodeProcessExecutor
    from dsnnml.service.stage_manifest import stage_fingerprint

    order = context.extra["production_order"]
    validate_image_order(profile, order, context.device, context.delivery_options)
    if context.extra.get("run_resume_sources") or context.extra.get("stage_restore_sources"):
        raise ValueError("image execution does not support retry or stage reuse")
    node = profile.graph.nodes[0]
    source = ArtifactRef.from_value(order["data_bindings"][node.node_id + ".training_data"])
    inputs = {"training_data": source}
    identity = stage_fingerprint(profile, COMPONENT, node_id=node.node_id, inputs=inputs,
                                 execution_parameters={**node.parameters, "device": context.device},
                                 config_digest=context.extra["config_digest"])
    envelope = NodeExecutionEnvelope.from_profile(profile, COMPONENT, inputs=inputs, execution_fingerprint=identity)
    runtime = NodeRuntimeResources.from_local_workspace(context.job_id, context.job_dir, device=context.device,
                                                        metadata={"image_initialization_policy": "fresh"})
    result = NodeProcessExecutionBackend(build_image_worker_registry,
        executor_factory=partial(NodeProcessExecutor, timeout_seconds=120)).execute(
            NodeExecutionRequest(context.job_id + ":image", envelope, runtime), cancellation_token=context.cancellation_token)
    if context.cancellation_token is not None:
        context.cancellation_token.raise_if_requested("image_run_finalize")
    root = runtime.local_workspace()
    model, card_path = root / "image_delivery/model.onnx", root / "image_delivery/card.json"
    if result.artifacts != {"model": str(model), "base_card": str(card_path)}:
        raise ValueError("unexpected image worker output paths")
    card = json.loads(card_path.read_bytes())
    receipt = result.output_artifacts["predictions"]
    model_bytes = verified_image_bytes(model, card["model"])
    if (card["job_id"] != context.job_id or card["component"] != COMPONENT
            or card["training"]["device"] != context.device
            or card["dataset"]["checksum"] != source.checksum or card["model"]["checksum"] != receipt.checksum
            or card["evaluation"]["metrics"] != result.metrics or len(model_bytes) != card["model"]["size_bytes"]):
        raise ValueError("image worker receipt does not match its immutable order or selected model")
    # Reuse ordinary Run download path without a second copy of the weight file.
    context.model_path.parent.mkdir(parents=True, exist_ok=True)
    os.link(model, context.model_path)
    with context.card_path.open("x", encoding="utf-8") as stream:
        json.dump(card, stream, ensure_ascii=False, allow_nan=False)
    return dict(result.outputs["summary"], component=COMPONENT, image_model=card["model"])


def verified_image_bytes(path, identity):
    if not isinstance(identity, dict):
        raise ValueError("image model receipt must be an object")
    if path.is_symlink() or path.resolve() != path.absolute() or not path.is_file():
        raise ValueError("image model must be a regular Run artifact")
    with path.open("rb") as source:
        payload = source.read(MAX_MODEL_BYTES + 1)
    if (not 0 < len(payload) <= MAX_MODEL_BYTES or identity.get("size_bytes") != len(payload)
            or identity.get("checksum") != "sha256:" + hashlib.sha256(payload).hexdigest()):
        raise ValueError("image model bytes no longer match the Run receipt")
    return payload


def open_image_download(path, identity):
    return io.BytesIO(verified_image_bytes(path, identity))
