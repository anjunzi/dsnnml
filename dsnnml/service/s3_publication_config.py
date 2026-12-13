"""Independent maintainer output scope. Loading never connects or enables a Run.

The v1 scope is LSTM ONNX/card/manifest only; v2 explicitly selects a field
delivery including pinned inference metadata. The independent v3 selects one
same-grid temporal execution shape; v4 selects preset frozen CNN/LSTM. The v5
scope explicitly pins a custom CNN source plus preset LSTM, not a new component.
The independent v6 pins a preset/custom CNN source plus a saved LSTM definition.
The independent v7 pins preset POD/saved GNN/original decoder, not derived POD.
The independent v8 pins derived POD/saved GNN/original decoder.
v9 selects an explicit list of preset delivery routes at one approved prefix.
No version grants
runtime eligibility merely by loading a configuration.
Checkpoints, credentials, arbitrary
HTTP targets and input-cache permissions do not belong to this configuration.
"""

import hashlib
import json
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Optional, Tuple
from urllib.parse import urlsplit

from dsnnml._paths import is_reparse_point
from dsnnml.service.s3_artifact_store import S3StorageProfile

MAX_CONFIG_BYTES = 256 * 1024
MAX_PUBLICATION_BYTES = 256 * 1024 * 1024


class S3PublicationConfigurationError(ValueError):
    """Operator-safe rejection without paths, credentials or raw config text."""


@dataclass(frozen=True)
class S3PublicationConfig:
    sha256: str
    profile: S3StorageProfile
    component: Optional[str] = "LSTMBlackbox"
    execution_shape: Optional[str] = None
    variant_scope: Optional[str] = None
    components: Tuple[str, ...] = ()
    delivery_format: ClassVar[str] = "onnx"

    def __post_init__(self):
        if self.components and (self.component not in self.components or self.variant_scope is not None
                or self.execution_shape is not None or len(set(self.components)) != len(self.components)
                or not set(self.components) <= {"LSTMBlackbox", "GNNTopologyModel", "FieldSurrogate"}):
            raise S3PublicationConfigurationError("invalid preset delivery scopes")
        if self.variant_scope in ("graph_saved_gnn", "graph_derived_pod"):
            if self.component != "GNNTopologyModel" or self.execution_shape is not None:
                raise S3PublicationConfigurationError("saved GNN publication requires its fixed field scope")
        elif self.variant_scope is not None and (self.variant_scope not in ("custom_cnn_preset_lstm", "cnn_saved_lstm")
                or self.execution_shape != "cnn_temporal_v1" or self.component is not None):
            raise S3PublicationConfigurationError("unsupported or ambiguous publication variant scope")
        if self.execution_shape is not None:
            if self.component is not None or self.execution_shape not in {"same_grid_temporal_v1", "cnn_temporal_v1"}:
                raise S3PublicationConfigurationError("unsupported or ambiguous publication composition")
        elif self.component not in ("LSTMBlackbox", "FieldSurrogate", "GNNTopologyModel"):
            raise S3PublicationConfigurationError("unsupported publication component")

    @property
    def contract_version(self) -> str:
        if self.variant_scope is not None:
            return {"custom_cnn_preset_lstm": "v5", "cnn_saved_lstm": "v6",
                    "graph_saved_gnn": "v7", "graph_derived_pod": "v8"}[self.variant_scope]
        if self.execution_shape is not None:
            return "v4" if self.execution_shape == "cnn_temporal_v1" else "v3"
        return "v1" if self.component == "LSTMBlackbox" else "v2"

    @property
    def target_identity(self):
        """Fresh projection: a composition is never a fabricated component."""
        if self.execution_shape is not None:
            result = {"execution_shape": self.execution_shape}
        else:
            result = {"component": self.component}
        if self.variant_scope is not None:
            result["variant_scope"] = self.variant_scope
        return result

    @property
    def roles(self) -> Tuple[str, ...]:
        if self.component == "LSTMBlackbox":
            return ("model", "model_card", "manifest")
        return ("model", "model_card", "inference_metadata", "manifest")

    def require_separate_input(self, input_profile):
        """Reject overlapping configured scopes; does not audit remote IAM/DNS."""
        try:
            if (type(input_profile) is not S3StorageProfile
                    or input_profile.name == self.profile.name
                    or input_profile.write_prefixes or not input_profile.read_prefixes):
                raise ValueError("independent read-only input profile required")
            left, right = urlsplit(input_profile.endpoint_url), urlsplit(self.profile.endpoint_url)
            same_origin = ((left.scheme, left.hostname, left.port or 443)
                           == (right.scheme, right.hostname, right.port or 443))
            if same_origin and input_profile.bucket == self.profile.bucket:
                output = self.profile.write_prefixes[0]
                if any(output.startswith(p) or p.startswith(output) for p in input_profile.read_prefixes):
                    raise ValueError("input and output prefixes overlap")
        except (TypeError, ValueError, AttributeError):
            raise S3PublicationConfigurationError(
                "S3 output profile must be separate from read-only input scope"
            ) from None


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _finite(_):
    raise ValueError("non-finite JSON")


def _regular_absolute(path):
    path = Path(path)
    if (not path.is_absolute() or ".." in path.parts
            or any(p.is_symlink() or is_reparse_point(p) for p in (path, *path.parents))
            or not stat.S_ISREG(path.stat().st_mode)):
        raise ValueError("unsafe configuration file")
    return path


def load_publication_config(path, *, sha256):
    """Read an independently approved bounded file, without SDK/network access.

    This is an output configuration contract, not a publication/recovery permit.
    Runtime wiring must still bind the approved config to the durable Run intent.
    """
    try:
        if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
            raise ValueError("invalid approval")
        with _regular_absolute(path).open("rb") as stream:
            payload = stream.read(MAX_CONFIG_BYTES + 1)
        if len(payload) > MAX_CONFIG_BYTES or hashlib.sha256(payload).hexdigest() != sha256:
            raise ValueError("unapproved bytes")
        raw = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique,
                         parse_constant=_finite)
        if not isinstance(raw, dict):
            raise ValueError("unknown output contract")
        execution_shape = None
        variant_scope = None
        components = ()
        if raw.get("schema_version") == "s3-publication-service-v1":
            if set(raw) != {"schema_version", "profile"}:
                raise ValueError("legacy scope cannot acquire field output authority")
            component = "LSTMBlackbox"
        elif raw.get("schema_version") == "s3-publication-service-v2":
            if (set(raw) != {"schema_version", "profile", "component"}
                    or raw["component"] not in ("FieldSurrogate", "GNNTopologyModel")):
                raise ValueError("v2 requires one explicit supported field component")
            component = raw["component"]
        elif raw.get("schema_version") == "s3-publication-service-v3":
            if (set(raw) != {"schema_version", "profile", "execution_shape"}
                    or raw["execution_shape"] != "same_grid_temporal_v1"):
                raise ValueError("v3 requires one explicit supported composition")
            component = None
            execution_shape = raw["execution_shape"]
        elif raw.get("schema_version") == "s3-publication-service-v4":
            if (set(raw) != {"schema_version", "profile", "execution_shape"}
                    or raw["execution_shape"] != "cnn_temporal_v1"):
                raise ValueError("v4 requires explicit frozen CNN/LSTM composition")
            component = None
            execution_shape = raw["execution_shape"]
        elif raw.get("schema_version") == "s3-publication-service-v5":
            if (set(raw) != {"schema_version", "profile", "execution_shape", "variant_scope"}
                    or raw["execution_shape"] != "cnn_temporal_v1"
                    or raw["variant_scope"] != "custom_cnn_preset_lstm"):
                raise ValueError("v5 requires explicit custom CNN source and preset LSTM scope")
            component = None
            execution_shape, variant_scope = raw["execution_shape"], raw["variant_scope"]
        elif raw.get("schema_version") == "s3-publication-service-v6":
            if (set(raw) != {"schema_version", "profile", "execution_shape", "variant_scope"}
                    or raw["execution_shape"] != "cnn_temporal_v1"
                    or raw["variant_scope"] != "cnn_saved_lstm"):
                raise ValueError("v6 requires explicit CNN source and saved LSTM scope")
            component = None
            execution_shape, variant_scope = raw["execution_shape"], raw["variant_scope"]
        elif raw.get("schema_version") == "s3-publication-service-v7":
            if (set(raw) != {"schema_version", "profile", "component", "variant_scope"}
                    or raw["component"] != "GNNTopologyModel"
                    or raw["variant_scope"] != "graph_saved_gnn"):
                raise ValueError("v7 requires explicit preset POD and saved GNN fixed field scope")
            component, variant_scope = raw["component"], raw["variant_scope"]
        elif raw.get("schema_version") == "s3-publication-service-v8":
            if (set(raw) != {"schema_version", "profile", "component", "variant_scope"}
                    or raw["component"] != "GNNTopologyModel"
                    or raw["variant_scope"] != "graph_derived_pod"):
                raise ValueError("v8 requires explicit derived POD and saved GNN fixed field scope")
            component, variant_scope = raw["component"], raw["variant_scope"]
        elif raw.get("schema_version") == "s3-publication-service-v9":
            if (set(raw) != {"schema_version", "profile", "components"}
                    or not isinstance(raw["components"], list) or not 1 <= len(raw["components"]) <= 3):
                raise ValueError("explicit preset components required")
            components = tuple(raw["components"])
            component = components[0]
        else:
            raise ValueError("unknown output contract")
        if not isinstance(raw["profile"], dict):
            raise ValueError("invalid profile")
        fields = dict(raw["profile"])
        for key in ("read_prefixes", "write_prefixes"):
            prefixes = fields.get(key)
            if not isinstance(prefixes, list) or len(prefixes) != 1:
                raise ValueError("one explicit output prefix required")
            fields[key] = tuple(prefixes)
        profile = S3StorageProfile(**fields)
        port = urlsplit(profile.endpoint_url).port
        if port is not None and not 1 <= port <= 65535:
            raise ValueError("invalid HTTPS port")
        prefix = profile.write_prefixes[0]
        if (profile.read_prefixes != profile.write_prefixes
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,254}/", prefix)
                or any(part in ("", ".", "..") for part in prefix[:-1].split("/"))
                or not profile.max_object_bytes <= profile.max_publication_bytes <= (
                    16 * 1024**3 if components else MAX_PUBLICATION_BYTES)):
            raise ValueError("invalid bounded readback/output scope")
        if profile.ca_bundle is not None:
            _regular_absolute(profile.ca_bundle)
        return S3PublicationConfig(sha256=sha256, profile=profile, component=component,
                                   execution_shape=execution_shape, variant_scope=variant_scope, components=components)
    except (OSError, TypeError, ValueError, KeyError, AttributeError, RecursionError):
        raise S3PublicationConfigurationError(
            "Invalid or unapproved S3 publication configuration; independent output scope required"
        ) from None
