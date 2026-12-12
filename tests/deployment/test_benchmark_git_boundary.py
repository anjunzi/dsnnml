"""Real Git ignore decisions, without staging or removing benchmark evidence."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_validation_workspace_is_not_a_source_candidate():
    result = subprocess.run(
        ["git", "-c", "safe.directory=" + ROOT.as_posix(), "check-ignore", "--no-index", "-q",
         "benchmark/annulus-field/validation-first-new/selection/production_order.local.json"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("path,ignored", [
    ("benchmark/cifar100/raw/archive.tar.gz", True),
    ("benchmark/cifar100/custom-nesting/raw/file.json", True),
    ("benchmark/etth1/experiment/prepared-v2/order.json", True),
    ("benchmark/annulus-field/experiment/runs/run-id/card.json", True),
    ("benchmark/annulus-field/experiment/evidence/result.json", True),
    ("benchmark/annulus-field/validation-first-new/evaluation/independent_reference.npz", True),
    ("benchmark/annulus-field/README.md", False),
    ("benchmark/.gitignore", False),
    ("benchmark/README.md", False),
    ("sample_data/minimal_image_classifier/images.npz", False),
])
def test_benchmark_ignores_do_not_hide_source_guides_or_shipped_samples(path, ignored):
    result = subprocess.run(
        ["git", "-c", "safe.directory=" + ROOT.as_posix(), "check-ignore", "--no-index", "-q", path],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == (0 if ignored else 1), result.stderr
