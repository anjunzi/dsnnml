"""Inventory previously used sources; never grant independent-data eligibility."""

import argparse
import io
import json
from pathlib import Path

import pandas as pd

from scripts.diagnose_frozen_benchmarks import pinned
from scripts.prepare_skab_benchmark import NORMAL, load_raw
from scripts.run_skab_block_coverage import split_windows
from scripts.verify_etth1_transfer import sha, write_json
from scripts.verify_skab_new_experiments import REPORT_SHA


def check_rows(partitions, total_rows):
    occupied = {}
    for name, ranges in partitions.items():
        for start, stop in ranges:
            if not 0 <= start < stop <= total_rows or stop - start != 16:
                raise ValueError("invalid source-row window")
            for row in range(start, stop):
                if row in occupied:
                    raise ValueError("overlapping source rows")
                occupied[row] = name
    return {name: dict(windows=len(ranges), covered_source_rows=16 * len(ranges))
            for name, ranges in partitions.items()}


def run(root, output):
    raw = load_raw(NORMAL, root / "prepared-official-20261202-b/raw")
    frame = pd.read_csv(io.BytesIO(raw), sep=";")
    _, generated = split_windows(frame)
    source = root / "prepared-block-development-20261205-b/split_rows.json"
    recorded = json.loads(source.read_bytes())
    if recorded != generated:
        raise ValueError("recorded block split no longer matches raw source")
    counts = check_rows(recorded, len(frame))
    report = json.loads(pinned(root / "prepared-block-development-20261205-b/development_report.json", REPORT_SHA))
    if (report["normal_source_sha256"] != sha(raw) or report["split_rows_sha256"] != sha(source.read_bytes())
            or report["counts"] != {name: entry["windows"] for name, entry in counts.items()}):
        raise ValueError("coverage differs from frozen development evidence")
    protocols = [
        ("prepared-official-20261202-b", "sources", range(0, 3)),
        ("prepared-new-experiments-20261205-b", "files", range(3, 6)),
        ("prepared-prefix-calibration-20261206", "files", range(6, 9)),
        ("prepared-normal-adaptation-20261206", "files", range(9, 12)),
    ]
    registry = {}
    for directory, key, indices in protocols:
        path = root / directory / "protocol.json"
        payload = path.read_bytes()
        protocol = json.loads(payload)
        expected = {f"data/valve1/{i}.csv" for i in indices}
        actual = set(protocol[key]) - {NORMAL}
        if actual != expected:
            raise ValueError("historical experiment inventory changed")
        for experiment in sorted(expected):
            registry[experiment] = dict(evidence_protocol=directory + "/protocol.json",
                protocol_sha256=sha(payload), observed_source_identity=protocol[key][experiment],
                status="previously_evaluated_development_only", independent_acceptance_eligible=False)
    output.mkdir(parents=True, exist_ok=False)
    destination = output / "inventory.json"
    write_json(destination, dict(schema="skab-normal-coverage-inventory-v1", normal_source_sha256=sha(raw),
        source_rows=len(frame), recorded_split_sha256=sha(source.read_bytes()), partitions=counts,
        source_rows_disjoint=True, independent_experiments_in_normal_split=1,
        adjacent_correlated_partitions=True, independent_normal_validation_available=False,
        previously_used_experiments=registry, new_experiment_contents_read=False,
        training_performed=False, service_changed=False,
        gaps=["Independent normal recordings with operating-condition/calibration identity",
              "Predeclared fit/calibration/validation splits across separate recordings",
              "Fresh anomaly evaluation only after normal validation gate passes"],
        limitation="Local protocol inventory is not a complete access log or external approval; unknown sources stay unqualified."))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.root, args.output))
