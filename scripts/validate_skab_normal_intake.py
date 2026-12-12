"""Offline metadata checks only; never confer dataset or production approval."""

import argparse
import json
import re
from pathlib import Path

from scripts.prepare_skab_benchmark import SENSORS

TEXT_FIELDS = {"recording_id", "source_uri", "equipment_id", "operating_condition", "calibration_id",
               "normal_evidence", "license", "recording_group", "partition", "prior_use"}
FIELDS = TEXT_FIELDS | {"source_sha256", "sensors", "sampling_hz"}


def validate(manifest):
    if (not isinstance(manifest, dict) or set(manifest) != {"schema", "records"}
            or manifest["schema"] != "skab-normal-intake-v1"
            or not isinstance(manifest["records"], list) or not manifest["records"]):
        raise ValueError("invalid normal intake manifest")
    ids, hashes, groups, partitions = set(), set(), {}, set()
    for record in manifest["records"]:
        if (not isinstance(record, dict) or set(record) != FIELDS
                or any(not isinstance(record[key], str) or not record[key].strip()
                       or record[key] != record[key].strip() for key in TEXT_FIELDS)
                or not isinstance(record["source_sha256"], str)
                or not re.fullmatch("[0-9a-f]{64}", record["source_sha256"])
                or record["sensors"] != SENSORS or type(record["sampling_hz"]) not in (int, float)
                or record["sampling_hz"] != 1):
            raise ValueError("missing or invalid source/normal provenance metadata")
        partition = record["partition"]
        if partition not in {"fit", "calibration", "normal_validation"}:
            raise ValueError("invalid normal partition")
        if record["prior_use"] not in {"development", "not_previously_examined"}:
            raise ValueError("prior use must be explicitly declared")
        if partition == "normal_validation" and record["prior_use"] != "not_previously_examined":
            raise ValueError("previously used record cannot be independent validation")
        if record["recording_id"] in ids or record["source_sha256"] in hashes:
            raise ValueError("duplicate recording identity or content")
        group = record["recording_group"]
        if group in groups and groups[group] != partition:
            raise ValueError("related recording group crosses partitions")
        ids.add(record["recording_id"])
        hashes.add(record["source_sha256"])
        groups[group] = partition
        partitions.add(partition)
    if partitions != {"fit", "calibration", "normal_validation"}:
        raise ValueError("fit, calibration and normal validation records are all required")
    return dict(metadata_check_passed=True, records=len(ids), dataset_approved=False,
        training_ready=False, independent_validation_approved=False,
        pending=["Verify source bytes, digest, timestamps, finite readings and contiguous window counts",
                 "Maintainer review of normal evidence, prior-access history, operating scope and group independence",
                 "Freeze candidates and validation gates before any new evaluation"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(json.loads(args.manifest.read_bytes())), ensure_ascii=False, indent=2))
