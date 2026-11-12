import copy

import numpy as np
import pytest

from dsnnml.inference import InferenceEngine
from dsnnml.inference.transition import transition_registered_models
from tests.inference.test_session_switch import register


def setup(tmp_path):
    engine = InferenceEngine()
    refs = []
    for name, offset in (("high", 10.), ("low", 2.)):
        info = register(engine, tmp_path, name, offset, stateful=False)
        refs.append(dict(model_id=name, model_sha256=info.model_sha256,
                         input_names=["x"], input_units=["K"], output_names=["y"], output_units=["K"]))
    return engine, refs


def run(engine, refs, **kw):
    args = dict(inputs=[[1.], [1.], [1.]], times=[0., .5, 1.],
                window=dict(t_start=0., t_end=1., smoothness="c2"))
    args.update(kw)
    return transition_registered_models(engine, *refs, **args)


def test_actual_dual_onnx_and_weighted_outputs(tmp_path):
    engine, refs = setup(tmp_path)
    before = copy.deepcopy(refs)
    result = run(engine, refs)
    np.testing.assert_allclose(result["outputs"], [[11.], [7.], [3.]])
    assert result["high_weights"] == [1., .5, 0.]
    assert result["model_execution_verified"] and not result["physical_semantics_verified"]
    assert not result["session_mutated"] and refs == before
    assert run(engine, refs)["report_sha256"] == result["report_sha256"]


@pytest.mark.parametrize("change", ["unit", "digest", "time", "overflow", "shape"])
def test_invalid_request_before_execution(tmp_path, monkeypatch, change):
    engine, refs = setup(tmp_path)
    kw = {}
    if change == "unit":
        refs[1]["output_units"] = ["C"]
    elif change == "digest":
        refs[1]["model_sha256"] = "0" * 64
    elif change == "time":
        kw["times"] = [0., 1., .5]
    elif change == "overflow":
        kw["inputs"] = [[1e100]] * 3
    else:
        kw["inputs"] = [[1., 2.]] * 3
    monkeypatch.setattr(engine, "predict", lambda *a: pytest.fail("inference must not run"))
    with pytest.raises((ValueError, RuntimeError)):
        run(engine, refs, **kw)


def test_cancellation_between_models_returns_no_report(tmp_path):
    engine, refs = setup(tmp_path)
    checks = []

    def cancel():
        checks.append(True)
        if len(checks) == 7:
            raise RuntimeError("canceled before second model")

    with pytest.raises(RuntimeError, match="canceled"):
        run(engine, refs, check_cancelled=cancel)
    assert len(checks) == 7
