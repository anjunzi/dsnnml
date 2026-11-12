"""The installation verifier must distinguish episode recovery from cache reuse."""

import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.verify_installed_evolution import verify_fmu_recovery


def test_partial_verifier_loads_under_isolated_python():
    script = Path(__file__).resolve().parents[2] / "scripts/verify_installed_evolution.py"
    code = ("import runpy; namespace = runpy.run_path(" + repr(str(script)) + "); "
            "verify = namespace['load_partial_verifier'](); assert callable(verify)")
    result = subprocess.run([sys.executable, "-I", "-B", "-c", code],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def inputs(component="SACAgent"):
    return dict(component=component, source_job="first", stages=[{
        "cache_hit_count": 0, "cache_reusable": False}],
        source_summary={"history": [1, 2, 3], "updates": 7},
        summary={"resumed_from_episode": 3, "history": [1, 2, 3], "updates": 7,
                 "fmu_package": {"native_load_and_steps": "passed"}},
        episodes=3, source_model=b"policy", model=b"policy",
        source_fmu=b"old-package", fmu=b"rebuilt-package")


def test_sac_accepts_episode_recovery_without_fmu_byte_reuse():
    assert verify_fmu_recovery(**inputs()) == "episode_state"


@pytest.mark.parametrize("field,value", [
    ("resumed_from_episode", 2), ("history", [1]), ("updates", 8),
    ("fmu_package", {"native_load_and_steps": "failed"}),
])
def test_sac_rejects_incomplete_or_changed_training(field, value):
    arguments = inputs()
    arguments["summary"][field] = value
    with pytest.raises(ValueError):
        verify_fmu_recovery(**arguments)


@pytest.mark.parametrize("field,value", [
    ("model", b"changed"), ("stages", [{"cache_hit_count": 1, "cache_reusable": False}]),
    ("stages", [{"cache_hit_count": 0, "cache_reusable": True}]),
])
def test_sac_rejects_policy_change_or_generic_cache(field, value):
    arguments = inputs()
    arguments[field] = value
    with pytest.raises(ValueError):
        verify_fmu_recovery(**arguments)


@pytest.mark.parametrize("component", ["CNNFieldEncoder", "JointTemporalField"])
def test_other_components_require_exact_cached_artifacts_and_lineage(component):
    arguments = inputs(component)
    arguments["stages"] = [{"cache_hit_count": 1, "cache_origin": {"source_job_id": "first"}}]
    arguments["fmu"] = arguments["source_fmu"]
    assert verify_fmu_recovery(**arguments) == "stage_cache"
    for field, value in [("fmu", b"changed"), ("model", b"changed"),
                         ("stages", [{"cache_hit_count": 0}]),
                         ("stages", [{"cache_hit_count": 1, "cache_origin": {"source_job_id": "other"}}])]:
        invalid = deepcopy(arguments)
        invalid[field] = value
        with pytest.raises(ValueError):
            verify_fmu_recovery(**invalid)
