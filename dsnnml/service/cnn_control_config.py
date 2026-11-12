"""Service-owned control sources; never constructed from an external order.

Operators provision files/ACLs separately. Configuration creates no directory,
loads no ONNX, and is not an enable switch for public training admission.
"""

from dataclasses import dataclass
from pathlib import Path

from dsnnml.service.cnn_control_order import plan_order_control
from dsnnml.service.cnn_control_qualification import (
    MaintainerControlQualifications,
    inspect_qualified_control_policy,
)
from dsnnml.service.cnn_control_registry import CNNControlRegistry


@dataclass(frozen=True)
class CNNControlServiceConfig:
    registry_root: str
    qualifications_path: str

    def __post_init__(self):
        for field in ("registry_root", "qualifications_path"):
            value = getattr(self, field)
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError("control source requires an absolute configured path")
            path = Path(value)
            if not path.is_absolute():
                raise ValueError("control source requires an absolute configured path")
            object.__setattr__(self, field, str(path))
        self.sources()

    def sources(self):
        """Recheck paths each use; no sticky existence or approval observation."""
        root, qualifications = Path(self.registry_root), Path(self.qualifications_path)
        if (root.resolve(strict=True) != root or not root.is_dir()
                or qualifications.resolve(strict=True) != qualifications or not qualifications.is_file()):
            raise ValueError("control sources must be existing nonredirected directory/file")
        return CNNControlRegistry(root), MaintainerControlQualifications(qualifications)


def inspect_configured_order_control(order, *, device, config=None):
    """Read-only eligibility, not permission to submit/launch a training job."""
    planned = plan_order_control(order, device=device)
    if planned is None:
        return None
    if type(config) is not CNNControlServiceConfig:
        raise ValueError("CNN control service is not configured")
    registry, qualifications = config.sources()
    inspect_qualified_control_policy(registry, qualifications, planned.plan)
    return planned
