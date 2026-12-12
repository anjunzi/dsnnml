import json

import numpy as np
import pandas as pd
import pytest

from scripts import verify_skab_normal_adaptation as runner
from scripts.prepare_skab_benchmark import SENSORS
from scripts.verify_skab_normal_adaptation import bridge, fit_prefix


def source():
    return pd.DataFrame(dict(datetime=pd.date_range("2020-01-01", periods=256, freq="s"),
        **{key: np.arange(256, dtype=float) for key in SENSORS}, anomaly=0, changepoint=0))


def test_fit_and_calibration_disjoint_and_suffix_unparsed():
    raw = source().to_csv(index=False, sep=";").encode() + b"malformed;suffix\n"
    mean, scale, calibration, count = fit_prefix(raw)
    assert count == 8
    np.testing.assert_array_equal(mean, np.full(8, 63.5))
    np.testing.assert_allclose(scale, np.full(8, np.arange(128).std()))
    assert calibration[0, 0, 0] == 128


def test_bridge_cancels_embedded_training_normalization():
    x = np.ones((2, 16, 8)) * 7.
    adapted = bridge(x, np.full(8, 3.), np.full(8, 2.), np.full(8, 10.), np.full(8, 4.))
    np.testing.assert_allclose((adapted - 10.) / 4., 2.)


def test_calibration_does_not_change_fit_statistics():
    data = source()
    data.loc[128:, SENSORS] += 10000.
    mean, _, _, _ = fit_prefix(data.to_csv(index=False, sep=";").encode())
    np.testing.assert_array_equal(mean, np.full(8, 63.5))


def test_anomalous_prefix_not_trimmed():
    data = source()
    data.loc[200, "anomaly"] = 1
    with pytest.raises(ValueError, match="entirely normal"):
        fit_prefix(data.to_csv(index=False, sep=";").encode())


def test_constant_channel_rejected():
    data = source()
    data[SENSORS[0]] = 1.
    with pytest.raises(ValueError, match="too small"):
        fit_prefix(data.to_csv(index=False, sep=";").encode())


def test_adapter_persisted_before_evaluation_and_existing_output_refused(tmp_path, monkeypatch):
    data = source()
    suffix = data.iloc[:64].copy()
    suffix["datetime"] = pd.date_range("2020-01-01 00:04:16", periods=64, freq="s")
    suffix["anomaly"] = [0] * 32 + [1] * 32
    raw = pd.concat([data, suffix]).to_csv(index=False, sep=";").encode()
    output = tmp_path / "result"
    monkeypatch.setattr(runner, "official_identities", lambda paths: {paths[0]: dict(size=len(raw), git_blob="test")})
    monkeypatch.setattr(runner, "verify_blob", lambda *args: None)
    card = dict(normalization=dict(mean=[0.] * 8, scale=[1.] * 8))
    monkeypatch.setattr(runner, "pinned", lambda path, digest: json.dumps(card).encode())
    monkeypatch.setattr(runner, "urlopen", lambda *args, **kwargs: __import__("io").BytesIO(raw))

    class Runtime:
        calls = 0

        def run(self, unused, inputs):
            self.calls += 1
            if self.calls == 2:
                assert (output / "9-adapter.json").is_file()
            return [np.zeros((len(inputs["windows"]), 2), dtype=np.float32)]

    runtime = Runtime()
    monkeypatch.setattr(runner, "session", lambda model: runtime)
    result = json.loads(runner.run(tmp_path, output).read_text())
    assert runtime.calls == 2
    assert result["production_approved"] is False
    assert result["stage_gate_passed"] is False
    with pytest.raises(FileExistsError):
        runner.run(tmp_path, output)
