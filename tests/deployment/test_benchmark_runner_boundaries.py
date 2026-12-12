"""Runner selection and refusal checks with simulated HTTP, never training."""

import json
from types import SimpleNamespace

import pytest

from scripts import run_etth1_selection


@pytest.mark.parametrize("fault", ["none", "tie", "preflight", "failed", "nan"])
def test_etth1_selects_only_validation_and_preserves_new_output(tmp_path, monkeypatch, fault):
    from fastapi import testclient

    from dsnnml.service import app

    prepared, submissions = [], []
    output = tmp_path / "new-selection"
    base = {"recipe_snapshot": {"nodes": [{"parameters": {"seed": 42}}]}}

    def prepare(csv, destination, **kwargs):
        prepared.append(kwargs)
        destination.mkdir(exist_ok=False)
        order = destination / "production_order.json"
        order.write_text(json.dumps(base), encoding="utf-8")
        return order

    def response(data, status=200):
        return SimpleNamespace(status_code=status, json=lambda: data, text=json.dumps(data),
                               raise_for_status=lambda: None)

    class API:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, path, json):
            if path == "/production-orders/validate":
                return response({"submission_ready": fault != "preflight"})
            assert path == "/production-orders"
            submissions.append(json)
            return response({"job_id": str(len(submissions))})

        def get(self, path):
            assert path == "/jobs/" + str(len(submissions))
            # Holdout would choose the opposite model. It must not be consumed.
            score = .1 if len(submissions) == 1 else .2
            if fault == "tie":
                score = .1
            if fault == "nan":
                score = float("nan")
            return response({"status": "failed" if fault == "failed" else "succeeded",
                             "summary": {"best_val_loss": score, "best_epoch": 1,
                                         "holdout_rmse": 999 if len(submissions) == 1 else 0}})

    monkeypatch.setattr(run_etth1_selection, "prepare", prepare)
    monkeypatch.setattr(app, "create_app", lambda **kwargs: None)
    monkeypatch.setattr(testclient, "TestClient", lambda _: API())
    if fault in {"preflight", "failed", "nan"}:
        with pytest.raises((RuntimeError, ValueError), match="rejected|failed|invalid validation"):
            run_etth1_selection.run(tmp_path / "unused.csv", output, "a" * 64)
        assert not (output / "selection_report.json").exists()
        assert len(submissions) == (0 if fault == "preflight" else 1)
    else:
        report = run_etth1_selection.run(tmp_path / "unused.csv", output, "a" * 64)
        saved = report.read_bytes()
        result = json.loads(saved)
        assert result["selected"] == ("lr-3e-3" if fault == "tie" else "lr-3e-4")
        assert not result["original_holdout_present"]
        assert [r["recipe_snapshot"]["nodes"][0]["parameters"]["lr"] for r in submissions] == [.0003, .003]
        assert base["recipe_snapshot"]["nodes"][0]["parameters"] == {"seed": 42}
        with pytest.raises(FileExistsError):
            run_etth1_selection.run(tmp_path / "unused.csv", output, "a" * 64)
        assert report.read_bytes() == saved
    assert all(item == {"source_sha256": "a" * 64, "selection_only": True} for item in prepared)


@pytest.mark.parametrize("tool", ["executor", "production"])
@pytest.mark.parametrize("fault", ["test_split", "test_used"])
def test_cifar_refuses_disallowed_source_before_creating_workspace(tmp_path, tool, fault):
    from scripts import verify_cifar100_executor, verify_cifar100_production

    manifest = {"source_split": "official_test" if fault == "test_split" else "official_train",
                "official_test_used": fault == "test_used"}
    (tmp_path / "benchmark_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    workspace = tmp_path / "must-not-exist"
    entry = verify_cifar100_executor if tool == "executor" else verify_cifar100_production
    with pytest.raises((AssertionError, ValueError)):
        entry.verify(tmp_path / "never-opened.npz", workspace)
    assert not workspace.exists()
