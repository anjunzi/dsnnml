"""Frozen data identity for post-selection paired candidate evaluation."""

from dsnnml.domain.artifacts import ArtifactRef


def validate_assessment(spec, parameters=None, component="CNNFieldEncoder"):
    if not isinstance(spec, dict) or set(spec) != {"retention_data", "adaptation_data"}:
        raise ValueError("assessment requires exactly retention_data and adaptation_data")
    for role, value in spec.items():
        validate_assessment_artifact(value, parameters, component, role=role)


def validate_assessment_artifact(value, parameters=None, component="CNNFieldEncoder", *, role="dataset"):
    """Shared pinned dataset identity for preflight, training and paired readers."""
    contracts = {"CNNFieldEncoder": ({"npz", "application/x-npz"}, "grid-supervised-v1"),
                 "LSTMBlackbox": ({"parquet", "application/parquet"}, "timeseries-supervised-v1"),
                 "TransformerAnomalyDetector": ({"npz", "application/x-npz"}, "window-anomaly-v1"),
                 "GNNTopologyModel": ({"npz", "application/x-npz"}, "annulus-field-pairs-v1"),
                 "FieldSurrogate": ({"npz"}, "temporal-field-surrogate-v1")}
    if component not in contracts:
        raise ValueError("unsupported candidate assessment component")
    formats, contract = contracts[component]
    if not isinstance(value, dict):
        raise ValueError(role + " must be an ArtifactRef object")
    if not isinstance(value.get("metadata"), dict):
        raise ValueError(role + " requires metadata object")
    ref = ArtifactRef.from_value(value)
    ref.validate()
    if ref.kind != "dataset" or ref.format not in formats or not ref.checksum.startswith("sha256:"):
        raise ValueError(role + " requires a SHA-256 pinned " + contract + " dataset")
    if ref.metadata.get("contract_id") != contract:
        raise ValueError(role + " requires " + contract)
    version = ref.metadata.get("dataset_version")
    if (not isinstance(version, str) or not version.strip()
            or (component == "FieldSurrogate" and version != version.strip())):
        raise ValueError(role + " requires metadata.dataset_version")
    axes = ("sensor_variables",) if component == "TransformerAnomalyDetector" else ("input_variables", "output_variables")
    if component in {"GNNTopologyModel", "FieldSurrogate"}:
        axes = ("condition_variables", "field_variables")
    for axis in axes:
        names = ref.metadata.get(axis)
        if not isinstance(names, list) or not names or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in names) or len(set(names)) != len(names):
            raise ValueError(role + " requires unique metadata." + axis)
        if parameters is not None and names != parameters[axis]:
            raise ValueError(role + " variable order mismatch: " + axis)
    if component == "GNNTopologyModel":
        topology = ref.metadata.get("topology")
        if (not isinstance(topology, dict) or set(topology) != {"n_rings", "n_sectors", "n_vars"}
                or any(type(v) is not int or v < 1 for v in topology.values())
                or topology["n_vars"] != len(ref.metadata["field_variables"])):
            raise ValueError(role + " requires positive integer metadata.topology matching field variables")
        if parameters is not None and any(topology[key] != parameters[key] for key in topology):
            raise ValueError(role + " topology mismatch")
    return ref
