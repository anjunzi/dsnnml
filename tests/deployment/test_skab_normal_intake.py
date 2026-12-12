from copy import deepcopy

import pytest

from scripts.prepare_skab_benchmark import SENSORS
from scripts.validate_skab_normal_intake import validate


def manifest():
    return dict(schema="skab-normal-intake-v1", records=[dict(recording_id=str(i),
        source_uri="local-record-" + str(i), equipment_id="test-equipment", operating_condition="test-condition",
        calibration_id="test-calibration", normal_evidence="synthetic test only", license="test only",
        recording_group=str(i), partition=partition, prior_use="not_previously_examined",
        source_sha256=str(i) * 64, sensors=list(SENSORS), sampling_hz=1)
        for i, partition in enumerate(("fit", "calibration", "normal_validation"), 1)])


def test_metadata_success_is_never_dataset_approval():
    result = validate(manifest())
    assert result["metadata_check_passed"] is True
    assert result["training_ready"] is False
    assert result["independent_validation_approved"] is False


@pytest.mark.parametrize("field", ["normal_evidence", "license", "calibration_id", "operating_condition"])
def test_missing_provenance_rejected(field):
    data = manifest()
    del data["records"][0][field]
    with pytest.raises(ValueError):
        validate(data)


@pytest.mark.parametrize("field", ["source_sha256", "recording_id", "recording_group"])
def test_duplicate_or_related_source_rejected(field):
    data = manifest()
    data["records"][2][field] = data["records"][0][field]
    with pytest.raises(ValueError):
        validate(data)


def test_seen_validation_rejected():
    data = manifest()
    data["records"][2]["prior_use"] = "development"
    with pytest.raises(ValueError):
        validate(data)


def test_missing_partition_rejected():
    data = manifest()
    data["records"].pop()
    with pytest.raises(ValueError):
        validate(data)


def test_wrong_sensor_order_rejected():
    data = deepcopy(manifest())
    data["records"][0]["sensors"].reverse()
    with pytest.raises(ValueError):
        validate(data)
