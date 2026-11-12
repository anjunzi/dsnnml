import copy
import json

import pytest

from dsnnml.inference.benchmark import benchmark_registered_model
from tests.inference import test_sensitivity as sensitivity_fixtures


@pytest.fixture
def registered(tmp_path):
    return sensitivity_fixtures.registered.__wrapped__(tmp_path)


def case():
    return dict(name="linear", inputs=[[0, 1], [1, 1], [2, 2]], targets=[1, 4, 8],
                input_names=["a", "b"], input_units=["1", "1"], output_index=0,
                output_name="response", output_unit="1", metrics=[dict(name="rmse", threshold=0)],
                pass_rule="all", min_pass=1)


def test_real_model_outputs_and_immutable_request(registered):
    engine, info = registered
    values = [case()]
    original = copy.deepcopy(values)
    report = benchmark_registered_model(engine, info.model_id, info.model_sha256, values)
    assert values == original
    assert report["report"]["all_passed"] and report["model_execution_verified"]
    assert not report["dataset_binding_verified"]
    assert report["report"]["cases"][0]["metric_results"][0]["value"] == 0
    assert report["model"]["model_sha256"] == info.model_sha256
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("mutation", ["index", "width", "overflow", "bool", "target", "metric", "label", "empty"])
def test_preflight_never_predicts(registered, monkeypatch, mutation):
    engine, info = registered
    value = case()
    if mutation == "index":
        value["output_index"] = True
    elif mutation == "width":
        value["inputs"][0].pop()
    elif mutation == "overflow":
        value["inputs"][0][0] = 1e40
    elif mutation == "bool":
        value["inputs"][0][0] = True
    elif mutation == "target":
        value["targets"].pop()
    elif mutation == "metric":
        value["metrics"][0]["name"] = "custom"
    elif mutation == "label":
        value["input_names"] = ["a", "a"]
    else:
        value["inputs"] = []
    monkeypatch.setattr(engine, "predict", lambda *args: pytest.fail("invalid request executed model"))
    with pytest.raises(ValueError):
        benchmark_registered_model(engine, info.model_id, info.model_sha256, [value])


def test_identity_and_cancel(registered, monkeypatch):
    engine, info = registered
    monkeypatch.setattr(engine, "predict", lambda *args: pytest.fail("identity/cancel ignored"))
    with pytest.raises(ValueError, match="identity"):
        benchmark_registered_model(engine, info.model_id, "0" * 64, [case()])
    def cancel():
        raise RuntimeError("canceled")
    with pytest.raises(RuntimeError, match="canceled"):
        benchmark_registered_model(engine, info.model_id, info.model_sha256, [case()], check_cancelled=cancel)


def test_changed_targets_fail_and_multiple_cases_remain_separate(registered):
    engine, info = registered
    shifted = case()
    shifted.update(name="shifted", targets=[2, 5, 9])
    report = benchmark_registered_model(engine, info.model_id, info.model_sha256, [case(), shifted])
    assert not report["report"]["all_passed"]
    assert [c["passed"] for c in report["report"]["cases"]] == [True, False]
    assert report["submitted_samples"] == 6


def test_deadline_prevents_native_call(registered, monkeypatch):
    from dsnnml.inference import benchmark as module

    engine, info = registered
    ticks = iter([0., 2.])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(engine, "predict", lambda *args: pytest.fail("deadline ignored"))
    with pytest.raises(TimeoutError):
        benchmark_registered_model(engine, info.model_id, info.model_sha256, [case()], timeout_seconds=1)
