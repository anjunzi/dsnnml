"""Operator CLI mapping without starting an HTTP server or creating jobs."""

import os

import pytest

from scripts import serve


@pytest.mark.parametrize("mode", ["default", "preview", "enabled", "seeded", "both", "retry", "multi", "multi_retry"])
def test_cli_maps_tpe_operator_options_without_serving(tmp_path, monkeypatch, mode):
    if mode in ("enabled", "seeded", "both", "retry", "multi", "multi_retry") and os.name != "nt":
        pytest.skip("Enabled submission currently requires Windows")
    args = ["serve.py"]
    if mode != "default":
        args += ["--tpe-data-root", str(tmp_path), "--tpe-data-root", str(tmp_path / "second")]
    if mode in ("enabled", "both"):
        args += ["--enable-tpe-submission"]
    if mode in ("seeded", "both"):
        args += ["--enable-tpe-seeded-submission"]
    if mode == "retry":
        args += ["--enable-tpe-seeded-retry"]
    if mode == "multi":
        args += ["--enable-tpe-multi-submission"]
    if mode == "multi_retry":
        args += ["--enable-tpe-multi-retry"]
    calls = []
    sentinel = object()

    def create(**kwargs):
        calls.append(kwargs)
        return sentinel

    def run(app, **kwargs):
        assert app is sentinel

    monkeypatch.setattr("sys.argv", args)
    monkeypatch.setattr("dsnnml.service.app.create_app", create)
    monkeypatch.setattr("uvicorn.run", run)
    serve.main()
    assert len(calls) == 1
    assert calls[0]["tpe_submission_enabled"] is (mode in ("enabled", "both"))
    assert calls[0]["tpe_seeded_submission_enabled"] is (mode in ("seeded", "both"))
    assert calls[0]["tpe_seeded_retry_enabled"] is (mode == "retry")
    assert calls[0]["tpe_multi_submission_enabled"] is (mode == "multi")
    assert calls[0]["tpe_multi_retry_enabled"] is (mode == "multi_retry")
    assert calls[0]["tpe_data_roots"] == ([] if mode == "default" else [str(tmp_path), str(tmp_path / "second")])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("args", [
    ["--enable-tpe-submission"],
    ["--enable-tpe-seeded-submission"],
    ["--enable-tpe-seeded-retry"],
    ["--enable-tpe-multi-submission"],
    ["--enable-tpe-multi-retry"],
    ["--enable-tpe-multi-submission", "--tpe-data-root", "C:/data", "--execution-mode", "process"],
    ["--enable-tpe-multi-retry", "--tpe-data-root", "C:/data", "--execution-mode", "process"],
    ["--enable-tpe-seeded-retry", "--tpe-data-root", "C:/data", "--execution-mode", "process"],
    ["--enable-tpe-seeded-submission", "--tpe-data-root", "C:/data", "--execution-mode", "process"],
    ["--enable-tpe-submission", "--tpe-data-root", "C:/data", "--execution-mode", "process"],
])
def test_cli_rejects_unsafe_enablement_before_app(args, monkeypatch):
    monkeypatch.setattr("sys.argv", ["serve.py"] + args)
    monkeypatch.setattr("dsnnml.service.app.create_app", lambda **kw: pytest.fail("invalid CLI created app"))
    with pytest.raises(SystemExit) as caught:
        serve.main()
    assert caught.value.code == 2
