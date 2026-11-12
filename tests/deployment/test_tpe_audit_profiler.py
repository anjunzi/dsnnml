"""Diagnostic instrumentation only; no training, SQLite or subprocess effects."""

from types import SimpleNamespace

import pytest

from scripts.profile_tpe_delivery_audit import measure


def fixture():
    def original(*args, **kwargs):
        return {"read": True}
    execution = SimpleNamespace(execute_cnn_field=original)
    torch = SimpleNamespace(optim=SimpleNamespace(Adam=SimpleNamespace(step=original),
                                                  SGD=SimpleNamespace(step=original)),
                            onnx=SimpleNamespace(export=original), save=original)
    context = SimpleNamespace(runtime=SimpleNamespace(run_id="run", local_workspace=lambda: "trial-001"))
    return execution, torch, context, original


def test_counts_actual_repeated_inspections_and_restores():
    execution, torch, context, original = fixture()

    def operation():
        for _ in range(3):
            assert execution.execute_cnn_field(context, _inspect_progress=(2, 0)) == {"read": True}
        execution.execute_cnn_field(context, _selection_only=True)

    report, profile = measure(operation, execution, torch)
    assert report["numerical_calls"] == 4
    assert report["distinct_validations"] == 2
    assert sorted(row["calls"] for row in report["counts"]) == [1, 3]
    assert "function calls" in profile
    assert execution.execute_cnn_field is original
    assert torch.save is original


@pytest.mark.parametrize("target", ["adam", "sgd", "save", "export", "train"])
def test_forbids_mutating_routes_and_restores_after_failure(target):
    execution, torch, context, original = fixture()

    def operation():
        routes = {"adam": torch.optim.Adam.step, "sgd": torch.optim.SGD.step,
                  "save": torch.save, "export": torch.onnx.export,
                  "train": lambda: execution.execute_cnn_field(context)}
        routes[target]()

    with pytest.raises(AssertionError, match="audit diagnostic"):
        measure(operation, execution, torch)
    assert execution.execute_cnn_field is original
    assert torch.save is original
    assert torch.optim.Adam.step is original
    assert torch.optim.SGD.step is original
    assert torch.onnx.export is original


def test_propagates_invalid_evidence_without_success_report():
    execution, torch, _, original = fixture()

    def operation():
        raise ValueError("evidence changed")

    with pytest.raises(ValueError, match="evidence changed"):
        measure(operation, execution, torch)
    assert execution.execute_cnn_field is original


@pytest.mark.parametrize("changed", [False, True])
def test_publication_source_diagnostic_checks_authorities_without_writes(monkeypatch, changed):
    from dsnnml.service import tpe_publication as publication
    from scripts.profile_tpe_delivery_audit import inspect_publication_source

    repository, request, authorities, bill = object(), object(), [object()], {"bill": True}
    record = {"order": {}, "run": {}}
    checks = []
    monkeypatch.setattr(publication, "_publication_authorities", lambda *a, **k: authorities)
    monkeypatch.setattr(publication, "_source_bill", lambda run: bill)

    def check(repo, records):
        assert repo is repository and records is authorities
        checks.append(True)
        if changed and len(checks) == 3:
            raise ValueError("authority changed")

    def verify(repo, req, order, source, *, cancellation_token, _multi):
        assert repo is repository and req is request and source is bill and _multi
        for point in ("tpe_delivery_audit_snapshot", "tpe_delivery_lineage", "tpe_delivery_lineage_recheck"):
            cancellation_token.raise_if_requested(point)
        cancellation_token.raise_if_requested("tpe_publication_evidence")

    monkeypatch.setattr(publication, "_check_authorities", check)
    monkeypatch.setattr(publication, "_verify_source_bill", verify)
    if changed:
        with pytest.raises(ValueError, match="authority changed"):
            inspect_publication_source(repository, request, record, multi=True)
    else:
        inspect_publication_source(repository, request, record, multi=True)
    assert len(checks) == 3


def test_completed_mode_uses_read_only_loader(tmp_path, monkeypatch, capsys):
    pytest.importorskip("optuna")
    from dsnnml.service.tpe_order_contract import CONTRACT
    from scripts.profile_tpe_delivery_audit import main

    calls = []
    repository = SimpleNamespace(get_run_with_order=lambda run_id: {
        "order": {}, "run": {"internal_execution_contract": CONTRACT}})

    def readonly(path):
        assert path == tmp_path / "control_plane.sqlite3"
        return repository

    context = SimpleNamespace(stage_id="stage", node_id="cnn", envelope=object(), runtime=object())
    monkeypatch.setattr("dsnnml.service.order_repository.ReadOnlyRunRepository", readonly)
    monkeypatch.setattr("dsnnml.service.tpe_order_contract.prepare_tpe_order", lambda *a: {"context": context})
    monkeypatch.setattr("dsnnml.service.tpe_completion.load_completed_tpe_run",
                        lambda repo, root, run_id: calls.append((repo, root, run_id)))
    monkeypatch.setattr("dsnnml.service.tpe_publication.load_published_tpe_delivery",
                        lambda *a, **k: pytest.fail("completed mode selected publication-only audit"))
    assert main(["--jobs-root", str(tmp_path), "--run-id", "run", "--mode", "completed"]) == 0
    assert calls == [(repository, tmp_path, "run")]
    assert '"mode": "completed"' in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode,module,name", [
    ("export", "tpe_export_supervision", "inspect_multi_export_settlement"),
    ("recovery", "tpe_delivery_recovery_supervision", "inspect_multi_recovery_export_settlement"),
    ("publication", "tpe_publication", "load_published_multi_tpe_delivery"),
    ("completed", "tpe_completion", "load_completed_multi_tpe_run"),
    ("finalization", "tpe_completion", "inspect_closed_multi_finalization_failure"),
    ("prepared", "tpe_delivery_recovery", "load_multi_delivery_execution_prepared"),
])
def test_multi_contract_selects_only_vector_readers(tmp_path, monkeypatch, capsys, mode, module, name):
    pytest.importorskip("optuna")
    from dsnnml.service.tpe_order_contract import MULTI_CONTRACT
    from scripts.profile_tpe_delivery_audit import main

    calls = []
    repository = SimpleNamespace(get_run_with_order=lambda run_id: {
        "order": {}, "run": {"internal_execution_contract": MULTI_CONTRACT, "source_job_id": "source"}})
    context = SimpleNamespace(stage_id="stage", node_id="cnn", envelope=object(), runtime=object())
    monkeypatch.setattr("dsnnml.service.order_repository.ReadOnlyRunRepository", lambda path: repository)
    monkeypatch.setattr("dsnnml.service.tpe_order_contract.prepare_multi_tpe_order", lambda *a: {"context": context})
    monkeypatch.setattr("dsnnml.service.tpe_order_contract.prepare_tpe_order",
                        lambda *a: pytest.fail("vector diagnostic used scalar compiler"))
    monkeypatch.setattr("dsnnml.service." + module + "." + name, lambda *a: calls.append(a))
    assert main(["--jobs-root", str(tmp_path), "--run-id", "run", "--mode", mode]) == 0
    assert len(calls) == 1 and calls[0][0] is repository
    assert MULTI_CONTRACT in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("contract", [None, "unknown"])
def test_unknown_contract_cannot_enter_diagnostic(tmp_path, monkeypatch, contract):
    pytest.importorskip("optuna")
    from scripts.profile_tpe_delivery_audit import main

    repository = SimpleNamespace(get_run_with_order=lambda run_id: {
        "order": {}, "run": {"internal_execution_contract": contract}})
    monkeypatch.setattr("dsnnml.service.order_repository.ReadOnlyRunRepository", lambda path: repository)
    monkeypatch.setattr("dsnnml.service.tpe_order_contract.prepare_tpe_order",
                        lambda *a: pytest.fail("unknown contract reached compiler"))
    with pytest.raises(ValueError, match="execution contract"):
        main(["--jobs-root", str(tmp_path), "--run-id", "run", "--mode", "completed"])


def test_finalization_diagnostic_rejects_scalar_before_compilation(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    from dsnnml.service.tpe_order_contract import CONTRACT
    from scripts.profile_tpe_delivery_audit import main

    repository = SimpleNamespace(get_run_with_order=lambda run_id: {
        "order": {}, "run": {"internal_execution_contract": CONTRACT}})
    monkeypatch.setattr("dsnnml.service.order_repository.ReadOnlyRunRepository", lambda path: repository)
    monkeypatch.setattr("dsnnml.service.tpe_order_contract.prepare_tpe_order",
                        lambda *a: pytest.fail("unsupported diagnostic reached compiler"))
    monkeypatch.setattr("dsnnml.service.tpe_completion.inspect_closed_multi_finalization_failure",
                        lambda *a: pytest.fail("scalar diagnostic reached vector proof"))
    with pytest.raises(ValueError, match="requires multi-objective"):
        main(["--jobs-root", str(tmp_path), "--run-id", "run", "--mode", "finalization"])
    assert not list(tmp_path.iterdir())
