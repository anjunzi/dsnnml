"""Shared read-only data preflight; never trains or approves a source model."""

from dsnnml._paths import io_path
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_temporal import CONTRACT, temporal_parameters
from dsnnml.training.cnn_temporal_data import load_grid_sequence


def load_cnn_temporal_data(artifact, parameters):
    """Validate identity and read exactly the bytes used by preview or execution."""
    params = temporal_parameters(parameters)
    ref = ArtifactRef.from_value(artifact)
    if ref.kind != "dataset" or ref.format != "npz" or not ref.checksum or not ref.version.strip():
        raise ValueError("CNN temporal preflight requires a versioned checksum-pinned NPZ dataset")
    if ref.metadata.get("contract_id") != CONTRACT:
        raise ValueError("dataset contract_id must be " + CONTRACT)
    for name in ("input_variables", "target_variables"):
        if ref.metadata.get(name) != params[name]:
            raise ValueError("dataset metadata does not match ordered " + name)
    path = ref.local_path(verify_checksum=False)
    if path is None:
        raise ValueError("CNN temporal dataset must be materialized locally; no remote downloads")
    data = load_grid_sequence(io_path(path), params, expected_sha256=ref.checksum.split(":")[-1].lower())
    return ref, data


def validate_cnn_temporal_data(artifact, parameters):
    ref, data = load_cnn_temporal_data(artifact, parameters)
    return {**data.report(), "artifact_id": ref.artifact_id, "dataset_version": ref.version,
            "warnings_zh": ["只验证数据、采样和窗口；未校验来源CNN或其训练数据独立性。",
                            "有效数据不代表来源CNN已核验或已获发布批准；生产提交仍需固定来源身份和完整配方。"]}
