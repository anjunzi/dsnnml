"""Maintainer-approved S3 inputs for individually qualified execution shapes.

No credentials or download policy come from HTTP. The existing order/initial
Run transaction owns the complete source/local binding. The private cache is
not a substitute for the platform's caller authorization or a recovery grant.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import threading
import zipfile
import zlib
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy, deepcopy
from pathlib import Path
from urllib.parse import unquote, urlsplit

from dsnnml._paths import is_relative_to
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_architecture import validate_cnn_design_parameters
from dsnnml.domain.cnn_geometry import spatial_shape
from dsnnml.service.s3_artifact_store import S3ArtifactStoreError
from dsnnml.service.s3_dataset_materializer import S3DatasetMaterializer

FIELD = "s3_input_binding"
DYNAMIC_CONTRACTS = {
    "LSTMBlackbox": "timeseries-supervised-v1",
    "FieldSurrogate": "temporal-field-surrogate-v1",
    "GNNTopologyModel": "annulus-field-pairs-v1",
}
_preview = ContextVar("s3_preview", default=None)


class _Preview:
    temporary = None

    def directory(self, root):
        if self.temporary is None:
            root.mkdir(parents=True, exist_ok=True)
            self.temporary = tempfile.TemporaryDirectory(prefix=".preview-", dir=root)
        return Path(self.temporary.name)


@contextmanager
def preview_inputs(config):
    """Keep transient copies through dataset checks, never through submission."""
    if config is None or not config.max_cache_bytes:
        yield
        return
    scope = _Preview()
    token = _preview.set(scope)
    try:
        yield
    finally:
        _preview.reset(token)
        if scope.temporary is not None:
            with config.transfer_lock:
                scope.temporary.cleanup()


class S3InputError(ValueError):
    """Safe public error with no SDK credentials or endpoint response text."""


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def source_order_identity(order):
    """Logical idempotency excludes local placement, never source identity."""
    result = deepcopy(order)
    if FIELD in result:
        evidence = result[FIELD]
        result["data_bindings"] = source_data_bindings(order)
        def logical(entry):
            return {key: value for key, value in entry.items()
                    if key not in {"local", "mapping_path", "mapping_checksum"}}
        if evidence.get("contract") in {"s3-production-input-bindings-v2", "s3-production-input-bindings-v3", "s3-production-input-bindings-v4"}:
            result[FIELD] = {**evidence, "bindings": [logical(entry) for entry in _binding_entries(order)]}
        else:
            result[FIELD] = logical(evidence)
    return result


def _binding_entries(order):
    evidence = order[FIELD]
    if evidence.get("contract") == "s3-production-input-binding-v1":
        return [evidence]
    if evidence.get("contract") not in {"s3-production-input-bindings-v2", "s3-production-input-bindings-v3", "s3-production-input-bindings-v4"}:
        raise S3InputError("S3来源绑定版本无效。")
    entries = evidence.get("bindings")
    if evidence["contract"] == "s3-production-input-bindings-v4":
        if (not isinstance(entries, list) or not 3 <= len(entries) <= 32
                or len(entries) != len(order["data_bindings"])
                or any(not isinstance(entry, dict) for entry in entries)
                or {entry.get("binding_name") for entry in entries} != set(order["data_bindings"])):
            raise S3InputError("S3辨识来源绑定要求3至32个独立完整端口。")
        return entries
    count = 3 if evidence["contract"] == "s3-production-input-bindings-v3" else 2
    if (not isinstance(entries, list) or len(entries) != count
            or any(not isinstance(entry, dict) for entry in entries)
            or {entry.get("binding_name") for entry in entries} != set(order["data_bindings"])):
        raise S3InputError("S3多输入来源绑定不完整或重复。")
    return entries


def source_data_bindings(order):
    """Restore all original refs for idempotency and verified fresh retraining."""
    bindings = deepcopy(order["data_bindings"])
    for entry in _binding_entries(order):
        bindings[entry["binding_name"]] = deepcopy(entry["source"])
    return bindings


class S3ProductionInputs:
    """Explicit service-owned source allowlist; construction does no I/O.

    v1: exact pre-staged references. v2: one bounded, service-owned read prefix
    policy, with dynamic copies only on new orders and transient preflight.
    """

    def __init__(self, materializer: S3DatasetMaterializer, *, approved_sources, max_cache_bytes=0):
        if type(materializer) is not S3DatasetMaterializer:
            raise TypeError("S3 inputs require a service-owned materializer")
        self.materializer = materializer
        self.max_cache_bytes = max_cache_bytes
        self.transfer_lock = threading.Lock()
        self._admitting = False
        self._approved = {}
        for source, size in approved_sources:
            source.validate()
            if (source.kind != "dataset" or source.format not in {"parquet", "npz"}
                    or urlsplit(source.uri).scheme != "s3" or not source.version
                    or type(size) is not int or not 0 < size <= materializer.store.profile.max_object_bytes):
                raise ValueError("S3 approval requires versioned Parquet/NPZ dataset and bounded size")
            identity = _canonical(source.to_dict())
            if identity in self._approved:
                raise ValueError("duplicate S3 source approval")
            self._approved[identity] = size

    def admit(self, order, *, device):
        # Request-local permission, never used by queue, retry or recovery.
        request = copy(self)
        request._admitting = True
        return request.bind(order, device=device)

    def _device_allowed(self, device, component):
        # Device discovery and shape checks belong to production admission.
        return device == "cpu" or bool(self.max_cache_bytes and re.fullmatch(r"cuda:[0-9]+", device)
                                       and component in DYNAMIC_CONTRACTS)

    def bind(self, order, *, device):
        """Return a detached execution snapshot with a complete source record."""
        result = deepcopy(order)
        if FIELD in result:
            raise S3InputError("S3来源绑定仅可由服务生成，不能由请求提供。")
        bindings = result.get("data_bindings", {})
        sources = {name: ArtifactRef.from_value(value) for name, value in bindings.items()}
        remote = {name: ref for name, ref in sources.items() if urlsplit(ref.uri).scheme == "s3"}
        if not remote:
            self._reject_cache_paths(sources)
            return result
        nodes = result.get("recipe_snapshot", {}).get("nodes", [])
        if self.max_cache_bytes:
            components = {node.get("component") for node in nodes}
            route = ("GNNTopologyModel" if components - {"PINNConstraint"} == {"PODReducer", "GNNTopologyModel", "PODDecoder"}
                     else nodes[0]["component"] if len(nodes) == 1 else None)
            if (route not in DYNAMIC_CONTRACTS or len(remote) != len(bindings)
                    or any(ref.metadata.get("contract_id") != DYNAMIC_CONTRACTS[route] for ref in remote.values())
                    or any(part in {"", ".", ".."} for ref in remote.values()
                           for part in unquote(urlsplit(ref.uri).path[1:]).split("/"))):
                raise S3InputError("动态 S3 仅支持预置 LSTM、FieldSurrogate、POD→GNN→PODDecoder 的匹配数据合同和受控对象路径。")
        if len(nodes) > 1:
            if {node.get("component") for node in nodes} == {"PODReducer", "LSTMBlackbox", "PODDecoder"}:
                return self._bind_temporal(result, remote, device=device)
            return self._bind_field_chain(result, remote, device=device)
        component = nodes[0].get("component") if len(nodes) == 1 else None
        if component == "PODProjection":
            return self._bind_projection(result, remote, device=device)
        if component == "PODIdentification":
            return self._bind_identification(result, remote, device=device)
        port = {"SACAgent": "environment", "PODReducer": "snapshots", "DMDReducer": "snapshots",
                "KrylovReducer": "lti_system", "BalancedTruncationReducer": "lti_system", "RBFLifter": "interpolation_data"}.get(component, "training_data")
        delivery = "bundle" if component in {"PODReducer", "DMDReducer", "KrylovReducer", "BalancedTruncationReducer"} else "onnx"
        if (len(nodes) != 1 or component not in {"LSTMBlackbox", "CNNFieldEncoder", "FieldSurrogate", "TransformerAnomalyDetector", "SACAgent", "PODReducer", "DMDReducer", "KrylovReducer", "BalancedTruncationReducer", "ModalTruncationCompensator", "RBFLifter"}
                or len(bindings) != 1 or len(remote) != 1
                or next(iter(remote)) != str(nodes[0].get("node_id")) + "." + port
                or not self._device_allowed(device, component) or result.get("initialization_policy") != "fresh"
                or result.get("requested_delivery_format") != delivery
                or "training_control" in result
                or any(key in nodes[0].get("parameters", {}) for key in ("incremental", "hpo", "pinn"))):
            raise S3InputError("S3仅支持已验独立组件或预置场组合，CPU/fresh；独立POD/DMD/Krylov/平衡截断交付bundle，其余已验路径交付ONNX；不支持候选、任意组合或搜索。")
        name, source = next(iter(remote.items()))
        component = nodes[0]["component"]
        if source.format != {"LSTMBlackbox": "parquet", "CNNFieldEncoder": "npz", "FieldSurrogate": "npz", "TransformerAnomalyDetector": "npz", "SACAgent": "npz", "PODReducer": "parquet", "DMDReducer": "parquet", "KrylovReducer": "npz", "BalancedTruncationReducer": "npz", "ModalTruncationCompensator": "npz", "RBFLifter": "npz"}[component]:
            raise S3InputError("S3数据格式与组件不匹配：LSTM与独立POD/DMD须为各自合同的Parquet，其它已验组件须为各自合同的NPZ。")
        if component in {"PODReducer", "DMDReducer"} and source.metadata.get("contract_id") != "field-snapshots-v1":
            raise S3InputError("独立POD/DMD的S3输入须声明field-snapshots-v1合同。")
        if component in {"KrylovReducer", "BalancedTruncationReducer"} and source.metadata.get("contract_id") != "continuous-lti-v1":
            raise S3InputError("独立Krylov/平衡截断的S3输入须声明continuous-lti-v1合同。")
        parameters = nodes[0].get("parameters", {})
        if component == "RBFLifter" and (source.metadata.get("contract_id") != "rbf-interpolation-v1"
                or set(parameters) - {"c", "ridge", "field_variables"}):
            raise S3InputError("S3独立RBF须使用rbf-interpolation-v1五数组NPZ及预置c/ridge/field_variables参数；CPU/fresh/ONNX。")
        if component == "ModalTruncationCompensator":
            from dsnnml.domain.modal_parameters import validate_modal_parameters

            try:
                validate_modal_parameters(parameters)
                if source.metadata.get("contract_id") != "modal-supervision-npz-v1":
                    raise ValueError
            except (ValueError, TypeError):
                raise S3InputError("S3模态补偿须使用固定基底、显式互斥切分的modal-supervision-npz-v1及原受控参数；CPU/fresh/ONNX，不拟合POD基底或开放任意结构。") from None
        if component != "CNNFieldEncoder" and "component_definition" in parameters:
            raise S3InputError("此S3组件输入尚未开放自定义结构。")
        if component == "CNNFieldEncoder":
            try:
                # Reuse the pure architecture contract; never rewrite a saved
                # definition or infer an architecture from the storage format.
                validate_cnn_design_parameters(parameters)
                spatial_shape(parameters)
                if "spatial_dimension" in parameters:
                    raise ValueError("CNN dimension belongs in component_definition.architecture")
            except (ValueError, TypeError, KeyError):
                raise S3InputError("S3 CNN须使用有效预置二维或摘要固定的一/二/三维结构及匹配网格轴。") from None
        evidence = self._materialize_binding(name, source)
        if component == "RBFLifter":
            from dsnnml.service.rbf_artifact_validation import load_inputs

            try:
                load_inputs(evidence["local"], parameters=parameters)
            except (ValueError, OSError, KeyError, TypeError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
                raise S3InputError("S3 RBF固定输入未通过格式、形状、有限值或有界资源检查。") from exc
        result["data_bindings"][name] = deepcopy(evidence["local"])
        result[FIELD] = evidence
        return result

    def _bind_temporal(self, result, remote, *, device):
        from dsnnml.domain.execution import GraphExecutionProfile
        from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
        from dsnnml.domain.temporal_graph import SHAPE

        try:
            graph = ModelGraph.from_dict(result["recipe_snapshot"])
            profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
            pod = next(node for node in graph.nodes if node.component == "PODReducer")
            network = next(node for node in graph.nodes if node.component == "LSTMBlackbox")
            name = pod.node_id + ".snapshots"
            if (profile.shape.value != SHAPE or len(graph.nodes) != 3
                    or set(remote) != {name} or set(result["data_bindings"]) != {name}
                    or device != "cpu" or result.get("initialization_policy") != "fresh"
                    or result.get("requested_delivery_format") != "onnx" or "training_control" in result
                    or "initialization_source" in result
                    or any(key in node.parameters for node in graph.nodes
                           for key in ("incremental", "hpo", "pinn", "component_definition"))
                    or network.parameters.get("epochs", 4) > 256
                    or network.parameters.get("batch_size", 8) > 1024
                    or remote[name].format != "npz"
                    or remote[name].metadata.get("contract_id") != "same-grid-temporal-v1"):
                raise ValueError
        except (KeyError, TypeError, ValueError, StopIteration):
            raise S3InputError("S3同网格时序仅支持预置POD→LSTM→PODDecoder、CPU/fresh/ONNX及单一固定版本same-grid-temporal-v1 NPZ；不支持候选、派生结构、PINN或搜索，epochs≤256、batch_size≤1024。") from None
        # One immutable object and one external port: retain the existing v1
        # source/local record and its transaction/revalidation semantics.
        evidence = self._materialize_binding(name, remote[name])
        result["data_bindings"][name] = deepcopy(evidence["local"])
        result[FIELD] = evidence
        return result

    def _bind_identification(self, result, remote, *, device):
        from dsnnml.domain.execution import GraphExecutionProfile
        from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
        from dsnnml.domain.pod_identification_order import validate_pod_identification_order
        from dsnnml.domain.pod_identification_ports import identification_ports

        try:
            graph = ModelGraph.from_dict(result["recipe_snapshot"])
            profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
            node = graph.nodes[0]
            identification_ports(node.input_ports)
            names = {node.node_id + "." + port for port in node.input_ports}
            if (len(graph.nodes) != 1 or not 3 <= len(names) <= 32
                    or set(remote) != names or set(result["data_bindings"]) != names
                    or device != "cpu" or result.get("initialization_policy", "runtime_policy") != "runtime_policy"
                    or result.get("requested_delivery_format") != "bundle" or "training_control" in result
                    or "initialization_source" in result or set(node.parameters) != {"sample_period_seconds"}):
                raise ValueError
            validate_pod_identification_order(profile, result)
        except (KeyError, TypeError, ValueError):
            raise S3InputError("S3 PODIdentification要求独立固定basis及连续编号training/evaluation专用NPZ，共3至32个端口；CPU/runtime_policy/bundle，不支持fresh、神经训练参数或混合本地输入。") from None
        entries = [self._materialize_binding(name, remote[name]) for name in sorted(names)]
        for entry in entries:
            result["data_bindings"][entry["binding_name"]] = deepcopy(entry["local"])
        # v4 is this bounded identification contract, not arbitrary graph input.
        result[FIELD] = {"contract": "s3-production-input-bindings-v4", "bindings": entries}
        return result

    def _bind_projection(self, result, remote, *, device):
        from dsnnml.domain.execution import GraphExecutionProfile
        from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
        from dsnnml.domain.pod_projection_order import validate_pod_projection_order

        try:
            graph = ModelGraph.from_dict(result["recipe_snapshot"])
            profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
            node = graph.nodes[0]
            names = {node.node_id + "." + role for role in ("source", "basis", "trajectory")}
            if (len(graph.nodes) != 1 or set(remote) != names or set(result["data_bindings"]) != names
                    or device != "cpu" or result.get("initialization_policy", "runtime_policy") != "runtime_policy"
                    or result.get("requested_delivery_format") != "bundle" or "training_control" in result
                    or "initialization_source" in result or set(node.parameters) != {"sample_period_seconds"}):
                raise ValueError
            validate_pod_projection_order(profile, result)
        except (KeyError, TypeError, ValueError):
            raise S3InputError("S3 PODProjection仅支持三份专用source/basis/trajectory固定NPZ，CPU/runtime_policy/bundle；不训练，不支持fresh、候选、搜索或混合本地输入。") from None
        entries = [self._materialize_binding(name, remote[name]) for name in sorted(names)]
        for entry in entries:
            result["data_bindings"][entry["binding_name"]] = deepcopy(entry["local"])
        # v1 and shared-object v2 identities stay unchanged; v3 currently means
        # exactly this separately approved three-object projection contract.
        result[FIELD] = {"contract": "s3-production-input-bindings-v3", "bindings": entries}
        return result

    def _bind_field_chain(self, result, remote, *, device):
        from dsnnml.domain.gnn_incremental import field_candidate_nodes
        from dsnnml.domain.model_graph import ModelGraph

        try:
            graph = ModelGraph.from_dict(result["recipe_snapshot"])
            pod, network, decoder = field_candidate_nodes(graph)
            names = {pod.node_id + ".snapshots", network.node_id + ".conditions"}
            if (set(remote) != names or set(result["data_bindings"]) != names
                    or not self._device_allowed(device, "GNNTopologyModel") or result.get("initialization_policy") != "fresh"
                    or result.get("requested_delivery_format") != "onnx" or "training_control" in result
                    or decoder.parameters
                    or any(key in node.parameters for node in graph.nodes
                           for key in ("incremental", "hpo", "pinn", "component_definition"))
                    or any(ref.format != "npz" or ref.metadata.get("contract_id") != "annulus-field-pairs-v1"
                           for ref in remote.values())
                    or len({_canonical(ref.to_dict()) for ref in remote.values()}) != 1):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise S3InputError("S3显式场组合仅支持预置POD→GNN→PODDecoder及可选固定场PINN；CPU/fresh/ONNX，两个端口须绑定同一完整annulus-field-pairs-v1 NPZ引用，不支持候选、派生结构或搜索。") from None
        # One approved object, two independently recorded ports. Never fetch or
        # silently merge different identities to make their numerical shapes fit.
        names = sorted(names)
        first = self._materialize_binding(names[0], remote[names[0]])
        entries = []
        for name in names:
            entry = deepcopy(first)
            entry["binding_name"] = name
            result["data_bindings"][name] = deepcopy(entry["local"])
            entries.append(entry)
        result[FIELD] = {"contract": "s3-production-input-bindings-v2", "bindings": entries}
        return result

    def _materialize_binding(self, name, source):
        size = self._approved.get(_canonical(source.to_dict()))
        if self.max_cache_bytes:
            size = source.metadata.get("size_bytes")
            if (source.kind != "dataset" or source.format not in {"parquet", "npz"}
                    or not source.version.strip() or not source.metadata.get("contract_id")
                    or type(size) is not int or not 0 < size <= self.materializer.store.profile.max_object_bytes):
                raise S3InputError("动态 S3 数据须指定固定版本、合同 metadata.contract_id 和限额内的正整数 metadata.size_bytes。")
        if size is None:
            raise S3InputError("S3固定引用尚未由维护者登记，或与受审来源不一致。")
        try:
            if self.max_cache_bytes:
                with self.transfer_lock:
                    materialized = self.materializer.materialize(
                        source, size_bytes=size, reuse_only=not self._admitting,
                        max_cache_bytes=self.max_cache_bytes, preview=_preview.get())
            else:
                materialized = self.materializer.materialize(source, size_bytes=size, reuse_only=True)
        except (S3ArtifactStoreError, OSError, ValueError):
            if self.max_cache_bytes:
                raise S3InputError("S3 固定版本读取或副本校验失败；检查前缀权限、容量、版本、大小和摘要。") from None
            raise S3InputError("S3来源或已准备副本复验失败；请检查版本、权限和摘要，不会自动重新下载。") from None
        profile = self.materializer.store.profile
        return {
            "contract": "s3-production-input-binding-v1", "binding_name": name,
            "source": source.to_dict(), "local": materialized.local.to_dict(), "size_bytes": size,
            "storage_profile": profile.name, "endpoint_url": profile.endpoint_url.rstrip("/"),
            "region": profile.region, "mapping_path": str(materialized.mapping_path),
            "mapping_checksum": "sha256:" + hashlib.sha256(materialized.mapping_path.read_bytes()).hexdigest(),
        }

    def verify(self, order, *, device):
        """Rebind from original identity and compare every recorded field."""
        if FIELD not in order:
            self._reject_cache_paths({name: ArtifactRef.from_value(value)
                                      for name, value in order.get("data_bindings", {}).items()})
            return
        try:
            source = deepcopy(order)
            source["data_bindings"] = source_data_bindings(order)
            source.pop(FIELD)
            expected = self.bind(source, device=device)
            if _canonical(expected) != _canonical(order):
                raise ValueError
        except (KeyError, TypeError, ValueError, OSError):
            raise S3InputError("S3生产单来源绑定复验失败；保留原订单与副本，不授恢复许可。") from None

    def _reject_cache_paths(self, sources):
        root = self.materializer.root.resolve()
        for source in sources.values():
            local = source.local_path(verify_checksum=False)
            if local is not None and is_relative_to(local.resolve(), root):
                raise S3InputError("S3私有副本不能作为普通本地引用提交；须使用受审原对象引用。")


def prepare_s3_order(order, *, device, config, reuse_only=False):
    has_remote = any(urlsplit(str(value.get("uri", ""))).scheme == "s3"
                     for value in order.get("data_bindings", {}).values())
    if FIELD in order or has_remote:
        if config is None:
            raise S3InputError("当前服务未配置S3生产输入；请联系维护者登记并准备固定版本。")
    if config is None:
        return order
    if reuse_only:
        return config.bind(order, device=device)
    return config.admit(order, device=device)


def verify_s3_order(order, *, device, config):
    if FIELD in order and config is None:
        raise S3InputError("S3生产输入配置不可用；拒绝复用来源。")
    if config is not None:
        config.verify(order, device=device)
