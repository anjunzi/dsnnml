"""Frozen data identity for post-selection paired candidate evaluation."""

from dsnnml.domain.artifacts import ArtifactRef


def validate_assessment(spec, parameters=None, component="CNNFieldEncoder"):
    contracts = {"CNNFieldEncoder": ({"npz", "application/x-npz"}, "grid-supervised-v1"),
                 "LSTMBlackbox": ({"parquet", "application/parquet"}, "timeseries-supervised-v1")}
    if component not in contracts:
        raise ValueError("unsupported candidate assessment component")
    formats, contract = contracts[component]
    if not isinstance(spec, dict) or set(spec) != {"retention_data", "adaptation_data"}:
        raise ValueError("assessment requires exactly retention_data and adaptation_data")
    for role, value in spec.items():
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
        if not isinstance(version, str) or not version.strip():
            raise ValueError(role + " requires metadata.dataset_version")
        for axis in ("input_variables", "output_variables"):
            names = ref.metadata.get(axis)
            if not isinstance(names, list) or not names or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in names) or len(set(names)) != len(names):
                raise ValueError(role + " requires unique metadata." + axis)
            if parameters is not None and names != parameters[axis]:
                raise ValueError(role + " variable order mismatch: " + axis)
