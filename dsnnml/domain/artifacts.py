"""Immutable artifact references and graph input-port bindings."""

from __future__ import annotations

import hashlib
import re
import typing as _typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from dsnnml._paths import io_path, plain_path
from dsnnml.domain.model_graph import ModelGraph

_BINDING_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,255}")
_SHA256 = re.compile(r"(?:sha256:)?([0-9a-fA-F]{64})")


@dataclass(frozen=True)
class ArtifactRef:
    """Reference to immutable data owned by a platform or local test runtime."""

    artifact_id: str
    uri: str = ""
    kind: str = "dataset"
    format: str = ""
    checksum: str = ""
    version: str = ""
    metadata: _typing.Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_value(cls, raw: _typing.Dict[str, Any]) -> ArtifactRef:
        if not isinstance(raw, dict):
            raise ValueError("artifact reference must be an object with artifact_id")
        unknown = set(raw) - {
            "artifact_id", "uri", "kind", "format", "checksum", "version", "metadata"
        }
        if unknown:
            raise ValueError("unknown artifact reference fields: " + ", ".join(sorted(unknown)))
        if not isinstance(raw.get("metadata", {}), dict):
            raise ValueError("artifact.metadata must be an object")
        ref = cls(
            artifact_id=raw.get("artifact_id", ""),
            uri=raw.get("uri", ""),
            kind=raw.get("kind", "dataset"),
            format=raw.get("format", ""),
            checksum=raw.get("checksum", ""),
            version=raw.get("version", ""),
            metadata=dict(raw.get("metadata", {})),
        )
        ref.validate()
        return ref

    @classmethod
    def from_local_file(
        cls,
        artifact_id: str,
        path: _typing.Union[str, Path],
        *,
        kind: str = "stage_output",
        format: str = "",
        version: str = "1.0",
        metadata: _typing.Union[_typing.Dict[str, Any], None] = None,
    ) -> ArtifactRef:
        """Create a checksum-pinned reference for a produced local file."""
        resolved = plain_path(io_path(Path(path).resolve()).resolve())
        if not io_path(resolved).is_file():
            raise FileNotFoundError(f"artifact does not exist: {resolved}")
        digest = hashlib.sha256()
        with io_path(resolved).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        ref = cls(
            artifact_id=artifact_id,
            uri=resolved.as_uri(),
            kind=kind,
            format=format,
            checksum=f"sha256:{digest.hexdigest()}",
            version=version,
            metadata=dict(metadata or {}),
        )
        ref.validate()
        return ref

    def validate(self) -> None:
        for name in ("artifact_id", "uri", "kind", "format", "checksum", "version"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"artifact.{name} must be a string")
        if not self.artifact_id.strip():
            raise ValueError("artifact_id is required")
        if not isinstance(self.metadata, dict):
            raise ValueError("artifact.metadata must be an object")
        if self.checksum and _SHA256.fullmatch(self.checksum) is None:
            raise ValueError("checksum must be a SHA-256 hex digest")

    def to_dict(self) -> _typing.Dict[str, Any]:
        self.validate()
        return {
            key: value
            for key, value in {
                "artifact_id": self.artifact_id,
                "uri": self.uri,
                "kind": self.kind,
                "format": self.format,
                "checksum": self.checksum,
                "version": self.version,
                "metadata": dict(self.metadata),
            }.items()
            if value not in ("", {})
        }

    def fingerprint_dict(self) -> _typing.Dict[str, Any]:
        """Stable identity used by execution fingerprints.

        A produced stage artifact may be copied into another task directory
        during lineage restore. Its checksum is stable while its local URI is
        not, so the URI must not invalidate downstream cache reuse.
        """
        value = self.to_dict()
        if self.kind == "stage_output" and self.checksum:
            value.pop("uri", None)
        return value

    def local_uri_path(self) -> _typing.Union[Path, None]:
        """Decode a local/file URI without touching the file or verifying bytes."""
        if not self.uri:
            return None
        if re.match(r"^[A-Za-z]:[\\/]", self.uri):
            raw_path = self.uri
        else:
            parsed = urlparse(self.uri)
            if parsed.scheme not in ("", "file"):
                return None
            raw_path = unquote(parsed.path) if parsed.scheme == "file" else self.uri
            if parsed.scheme == "file" and parsed.netloc:
                raw_path = f"//{parsed.netloc}{raw_path}"
            if re.match(r"^/[A-Za-z]:/", raw_path):
                raw_path = raw_path[1:]
        return Path(raw_path)

    def local_path(self, *, verify_checksum: bool = True) -> _typing.Union[Path, None]:
        """Resolve a local/file URI; never download a remote artifact."""
        path = self.local_uri_path()
        if path is None:
            return None
        if not io_path(path).exists():
            raise FileNotFoundError(f"artifact does not exist: {path}")
        if self.checksum and verify_checksum:
            if not io_path(path).is_file():
                raise ValueError("checksum verification requires a file artifact")
            expected = _SHA256.fullmatch(self.checksum)
            assert expected is not None
            digest = hashlib.sha256()
            with io_path(path).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual = digest.hexdigest()
            if actual.lower() != expected.group(1).lower():
                raise ValueError(f"artifact checksum mismatch: {self.artifact_id}")
        return path


@dataclass(frozen=True)
class ArtifactBindingSet:
    """External inputs keyed exclusively by declared ``node_id.port``."""

    bindings: _typing.Dict[str, ArtifactRef]

    @classmethod
    def from_raw(
        cls,
        graph: ModelGraph,
        raw: _typing.Dict[str, _typing.Dict[str, Any]],
    ) -> ArtifactBindingSet:
        node_by_id = {node.node_id: node for node in graph.nodes}
        incoming = {(edge.target_node, edge.target_port) for edge in graph.edges}
        normalized: _typing.Dict[str, ArtifactRef] = {}
        for name, value in raw.items():
            if not isinstance(name, str) or _BINDING_NAME.fullmatch(name) is None:
                raise ValueError(f"invalid data binding name: {name}")
            if "." not in name:
                raise ValueError(f"data binding must use node_id.port: {name}")
            node_id, port = name.rsplit(".", 1)
            node = node_by_id.get(node_id)
            if node is None:
                raise ValueError(f"data binding node does not exist: {node_id}")
            if port not in node.input_ports:
                raise ValueError(f"unknown data input port: {name}")
            if (node_id, port) in incoming:
                raise ValueError(f"data binding conflicts with graph edge: {name}")
            normalized[name] = ArtifactRef.from_value(value)

        external_required = {
            f"{node.node_id}.{port}"
            for node in graph.nodes
            for port in node.input_ports
            if (node.node_id, port) not in incoming
        }
        missing = sorted(external_required - normalized.keys())
        if missing:
            raise ValueError("missing data bindings for graph inputs: " + ", ".join(missing))
        return cls(normalized)

    def to_dict(self) -> _typing.Dict[str, _typing.Dict[str, Any]]:
        return {name: artifact.to_dict() for name, artifact in sorted(self.bindings.items())}

    def for_node(self, node_id: str) -> _typing.Dict[str, ArtifactRef]:
        prefix = f"{node_id}."
        return {
            name[len(prefix) :]: artifact
            for name, artifact in self.bindings.items()
            if name.startswith(prefix)
        }


@dataclass
class GraphArtifactFlow:
    """Resolve external and upstream artifacts against graph ports.

    The flow is intentionally transport-agnostic. Produced references may
    point at local files today and object-store URIs in a future executor.
    """

    graph: ModelGraph
    external: ArtifactBindingSet
    _published: _typing.Dict[_typing.Tuple[str, str], ArtifactRef] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        self.graph.validate()

    def inputs_for_node(self, node_id: str) -> _typing.Dict[str, ArtifactRef]:
        node_by_id = {node.node_id: node for node in self.graph.nodes}
        if node_id not in node_by_id:
            raise ValueError(f"artifact flow node does not exist: {node_id}")
        resolved = self.external.for_node(node_id)
        for edge in self.graph.edges:
            if edge.target_node != node_id:
                continue
            source = node_by_id[edge.source_node]
            target = node_by_id[edge.target_node]
            if not source.output_ports or not target.input_ports:
                continue
            key = (edge.source_node, edge.source_port)
            artifact = self._published.get(key)
            if artifact is None:
                raise ValueError(
                    "upstream artifact has not been published: "
                    f"{edge.source_node}.{edge.source_port} -> "
                    f"{edge.target_node}.{edge.target_port}"
                )
            artifact.local_path()
            if edge.target_port in resolved:
                raise ValueError(
                    f"artifact input port resolved more than once: {node_id}.{edge.target_port}"
                )
            resolved[edge.target_port] = artifact
        return resolved

    def publish(
        self,
        node_id: str,
        outputs: _typing.Dict[str, _typing.Union[ArtifactRef, _typing.Dict[str, Any]]],
    ) -> None:
        node = next(
            (item for item in self.graph.nodes if item.node_id == node_id),
            None,
        )
        if node is None:
            raise ValueError(f"artifact flow node does not exist: {node_id}")
        for port, raw in outputs.items():
            if node.output_ports and port not in node.output_ports:
                raise ValueError(f"unknown artifact output port: {node_id}.{port}")
            artifact = raw if isinstance(raw, ArtifactRef) else ArtifactRef.from_value(raw)
            artifact.validate()
            key = (node_id, port)
            existing = self._published.get(key)
            if existing is not None and existing.to_dict() != artifact.to_dict():
                raise ValueError(f"artifact output port was already published: {node_id}.{port}")
            self._published[key] = artifact

    def to_dict(self) -> _typing.Dict[str, _typing.Dict[str, Any]]:
        return {
            f"{node_id}.{port}": artifact.to_dict()
            for (node_id, port), artifact in sorted(self._published.items())
        }
