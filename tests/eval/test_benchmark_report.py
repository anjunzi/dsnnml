import copy

import pytest

from dsnnml.eval.benchmark_report import evaluate_benchmark


def case():
    return dict(name="scalar", predictions=[1, 2, 3], targets=[1, 2, 3],
                metrics=[dict(name="r2", threshold=.99), dict(name="rmse", threshold=.01)],
                pass_rule="all", min_pass=1, output_name="temperature", output_unit="K")


@pytest.mark.parametrize("rule,minimum,passed", [("all", 1, False), ("any", 1, True), ("atleast", 2, False)])
def test_explicit_rules(rule, minimum, passed):
    value = case()
    value.update(predictions=[2, 3, 4], pass_rule=rule, min_pass=minimum)
    value["metrics"][0]["threshold"] = -1
    original = copy.deepcopy(value)
    report = evaluate_benchmark([value])
    assert report["report"]["all_passed"] is passed
    assert value == original and report["submitted_samples"] == 3
    assert not report["model_execution_verified"]


@pytest.mark.parametrize("mutation", ["nan", "bool", "unequal", "constant", "zero", "oneclass", "score", "duplicate", "rule", "unknown", "overflow"])
def test_undefined_or_invalid_refused(mutation):
    value = case()
    if mutation == "nan":
        value["predictions"][0] = float("nan")
    elif mutation == "bool":
        value["targets"][0] = True
    elif mutation == "unequal":
        value["targets"].pop()
    elif mutation == "constant":
        value["targets"] = [1, 1, 1]
    elif mutation == "zero":
        value["targets"][0] = 0
        value["metrics"] = [dict(name="mape", threshold=1)]
    elif mutation in {"oneclass", "score"}:
        value.update(targets=[1, 1, 1], predictions=[.1, .2, 2 if mutation == "score" else .3],
                     metrics=[dict(name="auc", threshold=.5)])
    elif mutation == "duplicate":
        value["metrics"] *= 2
    elif mutation == "rule":
        value["min_pass"] = 0
    elif mutation == "unknown":
        value["metrics"][0]["name"] = "eval(user_code)"
    else:
        value.update(predictions=[1e308] * 3, metrics=[dict(name="rmse", threshold=1)])
    with pytest.raises(ValueError):
        evaluate_benchmark([value])


def test_binary_ties_and_relative_units():
    value = case()
    value.update(targets=[0, 1], predictions=[.5, .5], metrics=[dict(name="f1", threshold=0), dict(name="auc", threshold=.5)])
    result = evaluate_benchmark([value])["report"]["cases"][0]["metric_results"]
    assert [m["value"] for m in result] == [0, .5]
    value.update(targets=[2, 2], predictions=[2.2, 2.2], metrics=[dict(name="mape", threshold=11), dict(name="max_rel_error", threshold=.11)])
    result = evaluate_benchmark([value])["report"]["cases"][0]["metric_results"]
    assert [m["value"] for m in result] == pytest.approx([10, .1])


def test_small_nonzero_units_are_not_rejected_or_inflated():
    value = case()
    value.update(targets=[2e-9, 3e-9, 4e-9], predictions=[1e-9, 2e-9, 3e-9],
                 metrics=[dict(name="r2", threshold=-1), dict(name="mape", threshold=50)])
    result = evaluate_benchmark([value])["report"]["cases"][0]["metric_results"]
    assert [m["value"] for m in result] == pytest.approx([-.5, (1/2 + 1/3 + 1/4)/3*100])


@pytest.mark.parametrize("mode", ["empty", "cases", "rows", "total", "same_name"])
def test_budgets_and_duplicate_cases(mode):
    values = [case()]
    if mode == "empty":
        values = []
    elif mode == "cases":
        values *= 17
    elif mode in {"rows", "total"}:
        size = 2049 if mode == "rows" else 2048
        values[0].update(predictions=[1.] * size, targets=[1.] * size, metrics=[dict(name="rmse", threshold=1)])
        if mode == "total":
            values = [{**values[0], "name": str(i)} for i in range(5)]
    else:
        values *= 2
    with pytest.raises(ValueError):
        evaluate_benchmark(values)
