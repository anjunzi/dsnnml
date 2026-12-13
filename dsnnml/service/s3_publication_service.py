"""Service-owned publication lifecycle, separate from training and input access.

No CLI/HTTP enablement here. The maintainer owns the approved output client for
the lifetime of the manager. Failure closure works without credentials; retry
requires the original approved output scope and fresh source/stop/readback checks.
"""

import hashlib
import json
import logging
import re
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import S3PublicationConfig
from dsnnml.service.s3_publication_repository import FIELD
from dsnnml.service.s3_publication_upload import publish

_LOGGER = logging.getLogger(__name__)


def refresh(manager, job_id):
    """Caller holds the manager lock; SQLite, not a cached snapshot, owns receipts."""
    current = manager._orders.get_run(job_id)
    if current is None:
        raise OrderConflictError("publication Run disappeared")
    if job_id in manager._jobs:
        manager._jobs[job_id].clear()
        manager._jobs[job_id].update(current)
    manager._write_status_snapshot(current)
    return current


def close(manager, job_id, *, outcome):
    """No network, training, export, quarantine or invented stop observation."""
    with manager._lock:
        record = manager._orders.get_run_with_order(job_id)
        if record is None or not {FIELD, "s3_publication_preparation"}.intersection(record["run"]):
            raise OrderConflictError("publication closure requires a registered intent")
        if {"s3_publication_settlement", "s3_publication_preparation_settlement"}.intersection(record["run"]):
            return refresh(manager, job_id)
        if record["run"].get("status") == "pending":
            manager._orders.upsert_run({**record["run"], "status": "canceling" if outcome == "canceled" else "failed"})
            record = manager._orders.get_run_with_order(job_id)
        manager._orders.settle_publication(expected=record, config=None, outcome=outcome)
        return refresh(manager, job_id)


def retry_preview(job_id, *, preparation=False):
    """Pure report: real stop observation can persist evidence, so is not preview."""
    pending = (["preparation_evidence", "preparer_stop"] if preparation else ["publisher_stop"])
    explanation = ("准备失败恢复须在retry受理时核对当时固定草稿、未消费交接门禁、准备调用停止及原模型/卡/结果；"
                   if preparation else "仅发布恢复须在retry受理时重新核对原模型/卡、发布调用停止事实和固定版本；")
    return dict(schema_version="1.0", job_id=job_id, check_scope="retry_admission", eligible=False,
                checkpoint_eligibility="not_evaluated", checked=["publication_route"],
                idempotent_replay=False, existing_job_id=None, resolved_device=None,
                pending_checks=["publication_source", *pending, "fixed_version_readback", "execution_recheck"],
                issues=[dict(code="S3_PUBLICATION_RETRY_RECHECK_REQUIRED",
                             description_zh=explanation + "本只读预检不登记停止事实或授权执行，不检查训练检查点。")])


def public_status(run):
    """Allowlisted response, never expose internal intent/root/owner/credentials."""
    from copy import deepcopy

    state = run.get(FIELD)
    if state is None and "s3_publication_required" not in run:
        return None
    pending_status = "preparing" if state is None else "pending"
    if state is None and run.get("status") in {"failed", "canceled"}:
        # Freeze/metadata validation can fail before a preparation is recorded.
        # Display the negative terminal state without inventing a settlement,
        # stop proof or retry permission. Success still requires settlement.
        pending_status = run["status"]
    return dict(contract="s3-service-publication-v1", qualification="storage_receipt_only",
                status=run.get("s3_publication_settlement", run.get("s3_publication_preparation_settlement", {})).get(
                    "outcome", pending_status),
                source_run_id=run.get("s3_publication_retry", {}).get("origin_run_id", run["job_id"]),
                publication_only="s3_publication_retry" in run,
                objects=deepcopy((state or {}).get("receipts", {})))


def public_order(record):
    """Order endpoints historically include Runs; redact publication internals too."""
    from copy import deepcopy

    result = deepcopy(record)
    for run in [result.get("job"), *result.get("jobs", [])]:
        if not isinstance(run, dict):
            continue
        projection = public_status(run)
        if projection is not None:
            for key in tuple(run):
                if key == "s3_publication" or key.startswith("s3_publication_"):
                    run.pop(key)
            run["publication"] = projection
    return result


@dataclass(frozen=True)
class S3PublicationService:
    config: S3PublicationConfig
    store: S3RemoteArtifactStore
    writer_credentials: Optional[Callable] = field(default=None, repr=False, compare=False)

    def _writer(self):
        """One independent client per operation; never swap an in-flight client."""
        if self.writer_credentials is None:
            return nullcontext(self.store)
        return S3RemoteArtifactStore.connect(self.config.profile, **self.writer_credentials())

    def __post_init__(self):
        if (type(self.config) is not S3PublicationConfig or type(self.store) is not S3RemoteArtifactStore
                or self.store.profile != self.config.profile):
            raise ValueError("publication requires its independently approved output configuration/client")

    def for_order(self, order):
        """Use the frozen order on retries. Never mutate the shared target or client."""
        if not self.config.components:
            return self
        nodes = order.get("recipe_snapshot", {}).get("nodes", [])
        if not nodes or any("component_definition" in n.get("parameters", {}) for n in nodes):
            return None
        component = nodes[0].get("component") if len(nodes) == 1 else "GNNTopologyModel"
        if component not in self.config.components:
            return None
        return replace(self, config=replace(self.config, component=component))

    def matches(self, manager, context, order):
        """Only explicit multi-route config enables CUDA; temporal has its own scope."""
        from dsnnml.service.runner import DefaultJobRunner

        # Storage contract preparation alone is not numerical/HTTP/S3 admission.
        # Each qualified variant still requires its own exact approved scope.
        if self.config.variant_scope not in (None, "custom_cnn_preset_lstm", "cnn_saved_lstm",
                                             "graph_saved_gnn", "graph_derived_pod"):
            return False
        if manager is None or context is None:
            return False  # Loading an output profile alone grants no runtime authority.
        nodes = order.get("recipe_snapshot", {}).get("nodes", [])
        if not ((self.config.component in {"LSTMBlackbox", "FieldSurrogate", "GNNTopologyModel"}
                 or self.config.execution_shape in {"same_grid_temporal_v1", "cnn_temporal_v1"})
                and type(manager._runner) is DefaultJobRunner
                and (context.device == "cpu" or (self.config.components and re.fullmatch(r"cuda:[0-9]+", context.device)))
                and order.get("initialization_policy", "fresh") == "fresh"
                and order.get("requested_delivery_format") == "onnx"
                and not order.get("training_control")):
            return False
        if self.config.execution_shape == "cnn_temporal_v1":
            from dsnnml.service.cnn_temporal_inference_metadata import eligible_order

            try:
                saved_lstm = self.config.variant_scope == "cnn_saved_lstm"
                selected = eligible_order(order, saved_lstm=saved_lstm)
                if selected is None or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", order.get("order_id", "")):
                    return False
                graph, key, ref = selected
                if saved_lstm and "component_definition" not in graph["nodes"][1]["parameters"]:
                    return False
                if (set(order["data_bindings"]) != {key} or ref.get("kind", "dataset") != "dataset"
                        or ref.get("format") not in {"npz", "application/x-npz"}
                        or not re.fullmatch(r"sha256:[0-9a-f]{64}", ref.get("checksum", ""))):
                    return False
                # Selection inspects the authoritative source order, not a
                # caller's claim that a custom CNN is a preset. The original
                # worker receipt and actual export are checked at preparation.
                source = manager._orders.get_run_with_order(graph["nodes"][0]["parameters"]["source_job_id"])
                if source is None or source["run"].get("status") != "succeeded":
                    return False
                source_nodes = source["order"]["recipe_snapshot"]["nodes"]
                if len(source_nodes) != 1 or source_nodes[0]["component"] != "CNNFieldEncoder":
                    return False
                parameters = source_nodes[0]["parameters"]
                if self.config.variant_scope is None:
                    return "component_definition" not in parameters
                from dsnnml.domain.cnn_architecture import validate_cnn_design_parameters
                from dsnnml.domain.cnn_geometry import spatial_shape

                temporal = graph["metadata"]["cnn_temporal_data"]
                definition = validate_cnn_design_parameters(parameters)
                return ((saved_lstm or definition is not None)
                        and spatial_shape(parameters) == spatial_shape(temporal)
                        and parameters["input_variables"] == temporal["input_variables"])
            except (KeyError, TypeError, ValueError, StopIteration):
                return False
        if self.config.execution_shape == "same_grid_temporal_v1":
            from dsnnml.domain.model_graph import ModelGraph
            from dsnnml.domain.temporal_graph import validate_temporal_graph

            # Loading a profile is not admission. Require the actual immutable
            # order and exact preset shape, never a single LSTM impersonation.
            try:
                if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", order.get("order_id", ""))
                        or order.get("initialization_policy") != "fresh"
                        or any({"component_definition", "incremental", "hpo", "architecture", "pinn"}.intersection(
                            node.get("parameters", {})) for node in nodes)):
                    return False
                graph = ModelGraph.from_dict(order["recipe_snapshot"])
                validate_temporal_graph(graph)
                pod = next(n for n in graph.nodes if n.component == "PODReducer")
                key = pod.node_id + ".snapshots"
                bindings = order["data_bindings"]
                ref = bindings[key]
                return (set(bindings) == {key} and ref.get("kind", "dataset") == "dataset"
                        and ref.get("format") in {"npz", "application/x-npz"}
                        and isinstance(ref.get("version"), str) and bool(ref["version"].strip())
                        and bool(re.fullmatch(r"sha256:[0-9a-f]{64}", ref.get("checksum", ""))))
            except (KeyError, TypeError, ValueError, StopIteration):
                return False
        if self.config.component == "GNNTopologyModel":
            from dsnnml.domain.gnn_architecture import resolve_gnn_parameters
            from dsnnml.domain.gnn_incremental import field_candidate_nodes
            from dsnnml.domain.model_graph import ModelGraph

            # Same exact staged shape and optional fixed PINN rules as the
            # existing S3 input route; this does not authorize candidates.
            try:
                graph = ModelGraph.from_dict(order["recipe_snapshot"])
                pod, network, decoder = field_candidate_nodes(graph)
                if self.config.variant_scope in {"graph_saved_gnn", "graph_derived_pod"}:
                    derived_pod = self.config.variant_scope == "graph_derived_pod"
                    if (decoder.parameters or "component_definition" not in network.parameters
                            or ("component_definition" in pod.parameters) != derived_pod
                            or any({"architecture", "incremental", "hpo", "pinn"}.intersection(n.parameters) for n in graph.nodes)
                            or any("component_definition" in n.parameters for n in graph.nodes
                                   if n is not network and not (derived_pod and n is pod))
                            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", order.get("order_id", ""))):
                        return False
                    resolve_gnn_parameters(network.parameters)  # Exact pinned definition; no shadow structure.
                    if derived_pod:
                        from dsnnml.domain.pod_identity import resolve_field_pod_parameters

                        resolve_field_pod_parameters(pod.parameters)  # Exact saved POD; no inline configuration.
                    bindings = order["data_bindings"]
                    keys = {pod.node_id + ".snapshots", network.node_id + ".conditions"}
                    ref = bindings[pod.node_id + ".snapshots"]
                    aligned = json.dumps(ref, sort_keys=True, allow_nan=False) == json.dumps(
                        bindings[network.node_id + ".conditions"], sort_keys=True, allow_nan=False)
                    return (set(bindings) == keys and aligned
                            and ref.get("kind", "dataset") == "dataset"
                            and ref.get("format") in {"npz", "application/x-npz"}
                            and isinstance(ref.get("version"), str) and bool(ref["version"].strip())
                            and bool(re.fullmatch(r"sha256:[0-9a-f]{64}", ref.get("checksum", ""))))
                return not decoder.parameters and not any(
                    {"architecture", "incremental", "hpo", "pinn", "component_definition"}.intersection(node.parameters)
                    for node in graph.nodes)
            except (KeyError, TypeError, ValueError):
                return False
        if (len(nodes) != 1 or nodes[0].get("component") != self.config.component
                or {"architecture", "incremental", "hpo"}.intersection(nodes[0].get("parameters", {}))):
            return False
        parameters = nodes[0].get("parameters", {})
        if self.config.component == "FieldSurrogate":
            return "component_definition" not in parameters
        if "component_definition" in parameters:
            from dsnnml.domain.lstm_architecture import lstm_definition_for_parameters

            # Reuse the same definition/digest/dimension/parameter-budget check
            # as training. Do not repair a definition or add it to the old card.
            lstm_definition_for_parameters(parameters)
        return True

    def finish_local(self, manager, context, summary, acceptance):
        """Freeze only after the existing evaluator has finalized the model card."""
        from dsnnml.service.s3_publication_handoff import REQUIRED_CONTRACT
        from dsnnml.service.s3_publication_intent import freeze_publication_intent
        from dsnnml.service.s3_publication_repository import _json

        job_id = context.job_id
        with manager._lock:
            context.cancellation_token.raise_if_requested("publication_prepare")
            info = manager._jobs[job_id]
            info.update(summary=summary, acceptance=acceptance, acceptance_status=acceptance["status"],
                        s3_publication_required={"contract": REQUIRED_CONTRACT, "config_sha256": self.config.sha256})
            manager._persist(info)
        record = manager._orders.get_run_with_order(job_id)
        root = manager._job_dir(job_id).absolute()
        files = {"model": context.model_path.absolute().relative_to(root).as_posix(),
                 "model_card": context.card_path.absolute().relative_to(root).as_posix()}
        metadata = receipt = None
        if self.config.execution_shape == "cnn_temporal_v1":
            from dsnnml.service.cnn_temporal_inference_metadata import (
                validate_cnn_temporal_metadata,
            )

            receipt = context.extra.get("_cnn_temporal_inference_metadata_receipt")
            metadata = validate_cnn_temporal_metadata(root=root, model_path=context.model_path, order=record["order"],
                                                     source_run_id=job_id, receipt=receipt)
            expected_metadata = {
                None: "cnn-temporal-inference-metadata-v1",
                "custom_cnn_preset_lstm": "cnn-temporal-inference-metadata-v2",
                "cnn_saved_lstm": "cnn-temporal-inference-metadata-v3",
            }[self.config.variant_scope]
            if metadata["schema_version"] != expected_metadata:
                raise ValueError("CNN inference metadata differs from the approved publication scope")
            files["inference_metadata"] = receipt["path"]
        if self.config.execution_shape == "same_grid_temporal_v1":
            from dsnnml.service.temporal_inference_metadata import validate_temporal_metadata

            receipt = context.extra.get("_temporal_inference_metadata_receipt")
            metadata = validate_temporal_metadata(root=root, model_path=context.model_path, order=record["order"],
                                                 source_run_id=job_id, receipt=receipt)
            files["inference_metadata"] = receipt["path"]
        if self.config.component in {"FieldSurrogate", "GNNTopologyModel"}:
            from dsnnml.service.field_inference_metadata import validate_fixed_metadata
            from dsnnml.service.graph_field_inference_metadata import validate_graph_metadata

            receipt = context.extra.get("_field_inference_metadata_receipt")
            validate = validate_fixed_metadata if self.config.component == "FieldSurrogate" else validate_graph_metadata
            metadata = validate(root=root, model_path=context.model_path, order=record["order"],
                                source_run_id=job_id, receipt=receipt)
            if self.config.component == "GNNTopologyModel":
                expected_metadata = {None: "graph-field-inference-metadata-v1",
                                     "graph_saved_gnn": "graph-field-inference-metadata-v2",
                                     "graph_derived_pod": "graph-field-inference-metadata-v3"}[self.config.variant_scope]
                if metadata["schema_version"] != expected_metadata:
                    raise ValueError("GNN inference metadata differs from the approved publication scope")
            files["inference_metadata"] = receipt["path"]
        intent = freeze_publication_intent(
            config=self.config, source_root=root, source_run_id=job_id, order_id=record["order"]["order_id"],
            order_checksum="sha256:" + hashlib.sha256(_json(record["order"]).encode()).hexdigest(),
            files=files)
        if metadata is not None:
            frozen = json.loads(intent.payload)["objects"]
            if (frozen["inference_metadata"] != receipt
                    or {key: frozen["model"][key] for key in ("size_bytes", "checksum")} != metadata["model"]):
                raise ValueError("publication original bytes changed after semantic validation")
        # The existing LSTM exporter owns ONNX validation/numerical checks. Do
        # not re-export or rewrite its accepted bytes during publication.
        with manager._orders.publication_preparation(expected=record, intent=intent, config=self.config):
            context.cancellation_token.raise_if_requested("publication_prepare")
            manager._orders.register_publication_intent(
                expected=manager._orders.get_run_with_order(job_id), intent=intent, config=self.config)
        with manager._lock:
            refresh(manager, job_id)
        self.execute(manager, job_id, context.cancellation_token)

    def retry(self, manager, source, *, idempotency_key, reason):
        key = idempotency_key or ""
        if type(key) is not str or type(reason) is not str:
            raise OrderConflictError("publication retry request is invalid")
        job_id = ("retry-" + hashlib.sha256((source["run"]["job_id"] + "\0" + key).encode()).hexdigest()[:20]
                  if key else uuid.uuid4().hex[:12])
        # Network readback is deliberately outside the global manager lock.
        try:
            with self._writer() as writer:
                pending, replayed = manager._orders.reserve_publication_retry(
                    source=source, job_id=job_id, config=self.config, store=writer,
                    idempotency_key=key, reason=reason or "publication")
        except (OSError, ValueError, RuntimeError):
            raise OrderConflictError("publication retry source, stop proof, scope or readback is not ready") from None
        if replayed:
            return pending, True
        try:
            with manager._lock:
                token = CancellationToken()
                manager._jobs[job_id] = dict(pending)
                manager._cancel_tokens[job_id] = token
                manager._write_status_snapshot(pending)
                manager._futures[job_id] = manager._pool.submit(self.execute, manager, job_id, token)
        except Exception:
            try:
                close(manager, job_id, outcome="failed")
            finally:
                with manager._lock:
                    manager._futures.pop(job_id, None)
                    manager._cancel_tokens.pop(job_id, None)
            raise
        return pending, False

    def execute(self, manager, job_id, token):
        """Same original model/card, new publisher invocation; never call a runner."""
        def check():
            token.raise_if_requested("s3_publication")

        try:
            with self._writer() as writer:
                publish(manager._orders, expected=manager._orders.get_run_with_order(job_id),
                        config=self.config, store=writer, cancel_check=check)
                manager._orders.settle_publication(expected=manager._orders.get_run_with_order(job_id),
                                                   config=self.config, store=writer, outcome="succeeded",
                                                   cancel_check=check)
            with manager._lock:
                refresh(manager, job_id)
        except Exception:
            try:
                close(manager, job_id, outcome="canceled" if token.is_requested else "failed")
            except Exception:
                # Keep the durable journal/fence for later explicit reconciliation.
                # Never fall into ordinary failure cleanup or claim stopped/success.
                _LOGGER.exception("Could not settle publication Run %s; retaining evidence", job_id)
        finally:
            with manager._lock:
                manager._futures.pop(job_id, None)
                manager._cancel_tokens.pop(job_id, None)
