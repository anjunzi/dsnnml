"""Fast structural regression for repeated numerical proof at nested readers."""

import copy
from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_seed_root_publication_inspection as inspection
from dsnnml.service import tpe_seed_root_publication_settlement as settlement
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_seed_completion import _digest


@pytest.mark.parametrize("source_changed", [False, True])
def test_publication_settlement_proves_export_only_at_outer_fences(tmp_path, monkeypatch, source_changed):
    root = tmp_path / "run"
    root.mkdir()
    bill = dict(phase="exported", terminal_phase="exported", settlement_performed=True,
                charged_seconds=1., remaining_seconds=100., reserved_epochs=1, artifacts={})
    publication = dict(version="seeded-tpe-root-publication-v1", phase="published", run_id="run",
        source_bill_sha256=_digest(bill), run_success_authorized=False, publication_elapsed_seconds=1.,
        charged_seconds=2., remaining_seconds=99., reserved_epochs=1, artifacts={})
    record = dict(order={}, run={"job_id": "run", settlement.ROOT_EXPORT_SETTLEMENT_FIELD: bill,
                                settlement.ROOT_PUBLICATION_FIELD: publication})
    _publish(root / "seeded-tpe-root-publication.json", publication)

    class Repository:
        def get_run_with_order(self, run_id):
            assert run_id == "run"
            return copy.deepcopy(record)

    context = SimpleNamespace(stage_id="stage", node_id="node", envelope=None, runtime=None)
    for module in (inspection, settlement):
        monkeypatch.setattr(module, "prepare_seeded_tpe_order", lambda *args: {"context": context})
    monkeypatch.setattr(settlement, "inspect_root_publication_stopped", lambda *args: dict(
        elapsed_seconds_upper_bound=2., exitcode=0, timed_out=False))
    calls, events = [], []

    def prove(*args, **kwargs):
        calls.append("full_export_proof")
        events.append("proof")
        if source_changed and len(calls) == 2:
            return {**bill, "reserved_epochs": 2}
        return copy.deepcopy(bill)
    for module in (inspection, settlement):
        monkeypatch.setattr(module, "settle_root_export", prove)

    def files(root, bill, publication, context, verify_source):
        events.append("files")
        verify_source()
        return None
    monkeypatch.setattr(inspection, "_inspect_published_files", files)
    # Pin the committed report without mutating the repository under inspection.
    report = dict(version="seeded-tpe-root-publication-settlement-v1", run_id="run", phase="published",
        source_bill_sha256=_digest(bill), stopped=dict(elapsed_seconds_upper_bound=2., exitcode=0, timed_out=False),
        terminal_sha256=_digest(publication), receipt_sha256=_digest(publication),
        publication_seconds_observed=1., publication_seconds_upper_bound=2., charged_seconds=3.,
        remaining_seconds=98., reserved_epochs=1, artifacts={}, settlement_performed=True, run_success_authorized=False)
    record["run"][settlement.ROOT_PUBLICATION_SETTLEMENT_FIELD] = report
    if source_changed:
        with pytest.raises(ValueError, match="original export changed"):
            settlement.settle_root_publication(Repository(), tmp_path, "run", read_only=True)
        assert events == ["proof", "files", "proof"]
        return
    assert _bytes(settlement.settle_root_publication(Repository(), tmp_path, "run", read_only=True)) == _bytes(report)
    assert calls == ["full_export_proof", "full_export_proof"]
    assert events == ["proof", "files", "proof", "files"]
    calls.clear()
    inspection.load_published_seeded_root_delivery(Repository(), tmp_path, "run")
    # Public reading revalidates the settlement AND performs its own source proof.
    assert len(calls) == 3
