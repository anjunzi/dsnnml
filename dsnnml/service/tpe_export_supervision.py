"""Owned export-worker stop receipts; not settlement or publication approval."""

import copy
import hashlib
import os

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_delivery_audit import (
    reuse_committed_export,
    reuse_interrupted_export,
    reuse_multi_committed_export,
)
from dsnnml.service.tpe_delivery_reservation import FIELD
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT
from dsnnml.service.tpe_supervision import _binding, _validate_stop


def _export_binding(request, order, reserved, *, _multi=False):
    root, binding = _binding(request, order, multi=_multi)
    if (not isinstance(reserved, dict) or reserved.get("phase") != "reserved"
            or reserved.get("run_id") != request.runtime.run_id
            or reserved.get("delivery_authorized") is not False):
        raise ValueError("export supervision requires the original reserved delivery")
    result = {**binding, "version": "tpe-multi-export-supervision-v1" if _multi else "tpe-export-supervision-v1",
              "reservation_sha256": hashlib.sha256(_bytes(reserved)).hexdigest()}
    if any(os.path.lexists(root / name) for name in ("tpe-selection-start.json", "tpe-selection-export-budget.json")):
        try:
            raw = _read(root / "tpe-selection-export-budget.json")
            budget = _decode(raw)
        except (ValueError, OSError) as error:
            raise ValueError("selection export requires its original bound budget") from error
        if (_multi or not isinstance(budget, dict) or raw != _bytes(budget)
                or budget.get("version") != "tpe-selection-export-budget-v1"
                or budget.get("run_id") != root.name or budget.get("export_authorized") is not False
                or budget.get("reservation_sha256") != result["reservation_sha256"]):
            raise ValueError("selection budget does not bind the original export reservation")
        result.update(version="tpe-selection-export-supervision-v1", selection_budget_sha256=hashlib.sha256(raw).hexdigest())
    return root, result


def load_export_budget(repository, request, order, reserved, *, _multi=False):
    """Select one fully revalidated cost baseline, never add or refund bills."""
    root, binding = _export_binding(request, order, reserved, _multi=_multi)
    before = repository.get_run_with_order(root.name)
    if "selection_budget_sha256" not in binding and "tpe_selection_settlement" not in before["run"]:
        return reserved
    if _multi or "selection_budget_sha256" not in binding:
        raise ValueError("selection export cannot fall back to the old budget")
    from dsnnml.service.tpe_selection_supervision import load_selection_export_budget

    result = load_selection_export_budget(repository, request, order)
    if (hashlib.sha256(_bytes(result)).hexdigest() != binding["selection_budget_sha256"]
            or repository.get_run_with_order(root.name) != before):
        raise ValueError("selection export budget changed")
    return result


class TPEExportStopRecorder:
    """Use only as trusted NodeProcessExecutor owner callbacks, never client JSON."""
    _multi = False

    def __init__(self, repository, request, order, reserved):
        self.repository = repository
        self.request, self.order, self.reserved = copy.deepcopy((request, order, reserved))
        self.root, self.binding = _export_binding(self.request, self.order, self.reserved, _multi=self._multi)
        self.armed = self.recorded = False

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            authorities = None
            if "selection_budget_sha256" in self.binding:
                from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities

                authorities = capture_delivery_authorities(self.repository,
                    self.repository.get_run_with_order(self.root.name))
                self.repository._assert_authority(connection, authorities)
            self._arm()
            if authorities is not None:
                load_export_budget(self.repository, self.request, self.order, self.reserved)
                self.repository._assert_authority(connection, authorities)

    def _arm(self):
        record = self.repository.get_run_with_order(self.request.runtime.run_id)
        if (self.armed or self.recorded or not isinstance(record, dict)
                or record["order"] != self.order or record["run"].get("status") != "running"
                or record["run"].get("internal_execution_contract") != (MULTI_CONTRACT if self._multi else CONTRACT)
                or record["run"].get(FIELD) != self.reserved
                or _export_binding(self.request, self.order, self.reserved, _multi=self._multi) != (self.root, self.binding)
                or os.path.lexists(self.root / "tpe-delivery")
                or os.path.lexists(self.root / "tpe-export-supervised-exit.json")):
            raise ValueError("export supervision differs from unused reservation")
        if "selection_budget_sha256" in self.binding or "tpe_selection_settlement" in record["run"]:
            from dsnnml.service.tpe_cancellation import DurableTPECancellation
            budget = load_export_budget(self.repository, self.request, self.order, self.reserved, _multi=self._multi)
            if (budget["remaining_seconds"] <= 0
                    or DurableTPECancellation(self.repository, self.root.parent, self.root.name).is_requested):
                raise ValueError("selection export is canceled or exhausted")
        _publish(self.root / "tpe-export-reserved.json", self.reserved)
        _publish(self.root / "tpe-export-supervision-start.json", self.binding)
        self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("export stop requires its armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped, binding=self.binding, root=self.root)
        if (_decode(_read(self.root / "tpe-export-reserved.json")) != self.reserved
                or _decode(_read(self.root / "tpe-export-supervision-start.json")) != self.binding):
            raise ValueError("export intent or reservation changed")
        _publish(self.root / "tpe-export-supervised-exit.json", {
            "binding": self.binding, "stopped": stopped, "publication_authorized": False})
        self.recorded = True


class MultiTPEExportStopRecorder(TPEExportStopRecorder):
    """Vector export owner hooks; never promote a stop receipt to publication."""
    _multi = True


def inspect_multi_export_stopped(request, order, reserved):
    return inspect_export_stopped(request, order, reserved, _multi=True)


def inspect_export_stopped(request, order, reserved, *, _multi=False):
    root, binding = _export_binding(request, order, reserved, _multi=_multi)
    paths = [root / name for name in ("tpe-export-reserved.json", "tpe-export-supervision-start.json",
                                      "tpe-export-supervised-exit.json")]
    raw = [_read(path) for path in paths]
    receipt = _decode(raw[2])
    if (_decode(raw[0]) != reserved or _decode(raw[1]) != binding or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "publication_authorized"}
            or receipt["binding"] != binding or receipt["publication_authorized"] is not False):
        raise ValueError("export stopped receipt differs from reserved request")
    _validate_stop(receipt["stopped"], binding=binding, root=root)
    if [_read(path) for path in paths] != raw:
        raise ValueError("export stopped evidence changed")
    return {"tree_exit_status": "observed_empty_owned_job", "publication_authorized": False,
            "reservation_sha256": binding["reservation_sha256"],
            "receipt_sha256": hashlib.sha256(raw[2]).hexdigest(),
            "elapsed_seconds_upper_bound": receipt["stopped"]["elapsed_seconds"],
            "exitcode": receipt["stopped"]["tree"]["exitcode"], "timed_out": receipt["stopped"]["timed_out"]}


def load_multi_export_reservation(repository, request, order):
    return load_export_reservation(repository, request, order, _multi=True)


def load_export_reservation(repository, request, order, *, _multi=False):
    """Reload original budget bound to protected state, not infer export success."""
    root, _ = _binding(request, order, multi=_multi)
    raw, intent = _read(root / "tpe-export-reserved.json"), _read(root / "tpe-export-supervision-start.json")
    reserved = _decode(raw)
    _, binding = _export_binding(request, order, reserved, _multi=_multi)
    before = repository.get_run_with_order(request.runtime.run_id)
    if (_decode(intent) != binding or not isinstance(before, dict) or before["order"] != order
            or before["run"].get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)
            or not isinstance(before["run"].get(FIELD), dict)):
        raise ValueError("export reservation lacks protected request binding")
    current = before["run"][FIELD]
    phase = current.get("phase")
    terminal_raw = None
    if phase in {"reserved", "executing"}:
        expected = {**reserved, "phase": phase}
    elif phase in {"exported", "failed", "canceled"}:
        terminal_raw = _read(root / "tpe-delivery/terminal.json")
        terminal = _decode(terminal_raw)
        if (not isinstance(terminal, dict) or terminal.get("version") != "tpe-export-terminal-v1"
                or terminal.get("phase") != phase or terminal.get("run_id") != request.runtime.run_id
                or terminal.get("reservation_sha256") != binding["reservation_sha256"]):
            raise ValueError("export terminal does not bind original reservation")
        expected = {**reserved, **terminal}
    else:
        raise ValueError("unsupported export execution state")
    if (current != expected or repository.get_run_with_order(request.runtime.run_id) != before
            or _read(root / "tpe-export-reserved.json") != raw
            or _read(root / "tpe-export-supervision-start.json") != intent
            or (terminal_raw is not None and _read(root / "tpe-delivery/terminal.json") != terminal_raw)):
        raise ValueError("export reservation differs from protected state or changed")
    return reserved


@reuse_committed_export
def inspect_export_settlement(repository, request, order, *, cancellation_token=None, _uncommitted=False):
    """Verify committed export plus actual stop; no write or publication grant."""
    return _inspect_export_settlement(repository, request, order, cancellation_token=cancellation_token,
                                      _uncommitted=_uncommitted, multi=False)


@reuse_multi_committed_export
def inspect_multi_export_settlement(repository, request, order, *, cancellation_token=None):
    """Revalidate vector root artifacts and stop; no publication grant."""
    return _inspect_export_settlement(repository, request, order, cancellation_token=cancellation_token,
                                      _uncommitted=False, multi=True)


def _inspect_export_settlement(repository, request, order, *, cancellation_token, _uncommitted, multi):
    from dsnnml.service.cnn_execution import _sha256
    from dsnnml.service.tpe_delivery_reservation import _delivery_source, _multi_delivery_source
    from dsnnml.service.tpe_selection import inspect_tpe_multi_selection, inspect_tpe_selection

    load = load_multi_export_reservation if multi else load_export_reservation
    stop = inspect_multi_export_stopped if multi else inspect_export_stopped
    source_reader = _multi_delivery_source if multi else _delivery_source
    selector = inspect_tpe_multi_selection if multi else inspect_tpe_selection
    reserved = load(repository, request, order)
    budget = load_export_budget(repository, request, order, reserved, _multi=multi)
    root, binding = _export_binding(request, order, reserved, _multi=multi)
    before = repository.get_run_with_order(request.runtime.run_id)
    raw = _read(root / "tpe-delivery/terminal.json")
    terminal = _decode(raw)
    stopped = stop(request, order, reserved)
    keys = {"version", "run_id", "phase", "reservation_sha256", "execution_elapsed_seconds",
            "charged_seconds", "remaining_seconds", "reserved_epochs", "artifacts", "error_type",
            "publication_authorized"}
    if (not isinstance(terminal, dict) or set(terminal) != keys
            or terminal["version"] != "tpe-export-terminal-v1"
            or terminal["run_id"] != request.runtime.run_id
            or terminal["reservation_sha256"] != binding["reservation_sha256"]
            or terminal["publication_authorized"] is not False
            or before["run"].get(FIELD) != ({**reserved, "phase": "executing"}
                                          if _uncommitted else {**reserved, **terminal})
            or _decode(_read(root / "tpe-delivery/reservation.json")) != reserved):
        raise ValueError("export terminal differs from committed reservation")
    elapsed = terminal["execution_elapsed_seconds"]
    if (not all(_seconds(terminal[key]) for key in ("execution_elapsed_seconds", "charged_seconds", "remaining_seconds"))
            or terminal["charged_seconds"] != budget["charged_seconds"] + elapsed
            or terminal["remaining_seconds"] != max(0., budget["remaining_seconds"] - elapsed)
            or type(terminal["reserved_epochs"]) is not int
            or terminal["reserved_epochs"] != reserved["reserved_epochs"]
            or stopped["elapsed_seconds_upper_bound"] < elapsed):
        raise ValueError("export time or epoch accounting differs")
    phase = terminal["phase"]
    if phase == "exported":
        if (terminal["error_type"] is not None or elapsed >= budget["remaining_seconds"]
                or (not _uncommitted and (stopped["timed_out"] or stopped["exitcode"] != 0))):
            raise ValueError("export success conflicts with execution or supervisor outcome")
    elif phase not in {"failed", "canceled"} or not isinstance(terminal["error_type"], str) or not terminal["error_type"]:
        raise ValueError("invalid export terminal outcome")
    spec, source = source_reader(repository, root.parent, request.runtime.run_id, cancellation_token,
                                    _historical=True)
    if source != reserved["source"]:
        raise ValueError("export source differs from original reservation")
    selected = selector(spec["context"], spec["spec"],
        expected_journal_sha256=source["journal_sha256"], timeout_seconds=spec["timeout_seconds"],
        max_reserved_epochs=spec["max_reserved_epochs"])
    def stable(value):
        return {key: item for key, item in value.items() if key != "verification_elapsed_seconds"}
    if stable(selected) != stable(reserved["selection"]):
        raise ValueError("export selection changed")
    number = selected["selected_trial"]
    expected_paths = {"model": f"tpe-delivery/trial-{number:03d}/onnx/blackbox_step.onnx",
                      "checkpoint": f"tpe-delivery/trial-{number:03d}/cnn/cnn_field.pt",
                      "report": "tpe-delivery/report.json", "base_card": "tpe-delivery/card.json"}
    artifacts = terminal["artifacts"]
    if not isinstance(artifacts, dict) or set(artifacts) != (set(expected_paths) if phase == "exported" else set()):
        raise ValueError("export artifact manifest differs from terminal phase")
    def check_artifacts():
        for name, item in artifacts.items():
            if (not isinstance(item, dict) or set(item) != {"path", "sha256"}
                    or item["path"] != expected_paths[name]):
                raise ValueError("export artifact path differs from selected candidate")
            path = root / item["path"]
            if (path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > 1024 ** 3
                    or _sha256(path, spec["context"]) != item["sha256"]):
                raise ValueError("export artifact bytes differ from committed manifest")
    check_artifacts()
    if phase == "exported":
        for name in ("report", "base_card"):
            document = _decode(_read(root / artifacts[name]["path"]))
            training = document.get("training", {})
            hpo = training.get("hpo", {})
            expected_mse = (selected["selection_values"]["validation_standardized_mse"] if multi
                            else selected["selection_value"])
            if (training.get("best_val_loss") != expected_mse
                    or hpo.get("selected_trial") != number or hpo.get("search_identity") != selected["identity"]
                    or hpo.get("journal_sha256") != selected["journal_sha256"]
                    or hpo.get("test_used_for_selection") is not False):
                raise ValueError("export report differs from verified selection")
            if multi and (hpo.get("strategy") != "finite_tpe_multi_objective"
                          or hpo.get("spec") != spec["spec"]
                          or any(hpo.get(key) != selected[key] for key in
                                 ("objectives", "directions", "selection", "selection_values",
                                  "pareto_trials", "candidate_groups", "tie_break"))):
                raise ValueError("export multi-objective report differs from verified selection")
    check_artifacts()
    if (repository.get_run_with_order(request.runtime.run_id) != before
            or _read(root / "tpe-delivery/terminal.json") != raw
            or load(repository, request, order) != reserved
            or load_export_budget(repository, request, order, reserved, _multi=multi) != budget
            or stop(request, order, reserved) != stopped
            or source_reader(repository, root.parent, request.runtime.run_id, cancellation_token,
                                _historical=True)[1] != source):
        raise ValueError("export settlement evidence changed")
    upper = stopped["elapsed_seconds_upper_bound"]
    report = {"version": "tpe-export-settlement-evidence-v1", "run_id": request.runtime.run_id,
            "phase": "commit_uncertain" if _uncommitted else phase, "terminal_phase": phase,
            "identity": selected["identity"], "reservation_sha256": binding["reservation_sha256"],
            "terminal_sha256": hashlib.sha256(raw).hexdigest(), "stopped_receipt_sha256": stopped["receipt_sha256"],
            "artifacts": artifacts, "execution_seconds_observed": elapsed, "execution_seconds_upper_bound": upper,
            "charged_seconds": budget["charged_seconds"] + upper,
            "remaining_seconds": max(0., budget["remaining_seconds"] - upper),
            "reserved_epochs": reserved["reserved_epochs"], "settlement_performed": False,
            "publication_authorized": False}
    saved = before["run"].get("tpe_export_settlement")
    if saved is not None and saved != {**report, "settlement_performed": True}:
        raise ValueError("export settlement differs from protected receipt")
    return report


@reuse_interrupted_export
def inspect_interrupted_export(repository, request, order, *, cancellation_token=None):
    """Charge a stopped executing export with no terminal; do not approve files."""
    return _inspect_interrupted_export(repository, request, order, cancellation_token=cancellation_token, multi=False)


def inspect_multi_interrupted_export(repository, request, order, *, cancellation_token=None):
    return _inspect_interrupted_export(repository, request, order, cancellation_token=cancellation_token, multi=True)


def _inspect_interrupted_export(repository, request, order, *, cancellation_token, multi):
    from dsnnml.service.tpe_delivery_reservation import _delivery_source, _multi_delivery_source

    load = load_multi_export_reservation if multi else load_export_reservation
    stop = inspect_multi_export_stopped if multi else inspect_export_stopped
    source_reader = _multi_delivery_source if multi else _delivery_source
    reserved = load(repository, request, order)
    budget = load_export_budget(repository, request, order, reserved, _multi=multi)
    root, binding = _export_binding(request, order, reserved, _multi=multi)
    def observe():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_interrupted_export_inspection")
        if os.path.lexists(root / "tpe-delivery/terminal.json"):
            raise ValueError("interrupted export requires an absent terminal")
        return (repository.get_run_with_order(request.runtime.run_id),
                _read(root / "tpe-delivery/reservation.json"),
                stop(request, order, reserved),
                source_reader(repository, root.parent, request.runtime.run_id, cancellation_token,
                                 _historical=True)[1])
    before = observe()
    record, start, stopped, source = before
    if (record["run"].get(FIELD) != {**reserved, "phase": "executing"}
            or _decode(start) != reserved or source != reserved["source"]):
        raise ValueError("interrupted export differs from original consumed reservation")
    if (observe() != before or load(repository, request, order) != reserved
            or load_export_budget(repository, request, order, reserved, _multi=multi) != budget):
        raise ValueError("interrupted export evidence changed")
    upper = stopped["elapsed_seconds_upper_bound"]
    report = {"version": "tpe-interrupted-export-evidence-v1", "run_id": request.runtime.run_id,
              "phase": "interrupted", "identity": source["identity"],
              "reservation_sha256": binding["reservation_sha256"],
              "start_sha256": hashlib.sha256(start).hexdigest(), "terminal_sha256": None,
              "stopped_receipt_sha256": stopped["receipt_sha256"], "exitcode": stopped["exitcode"],
              "artifacts": None, "execution_seconds_observed": None, "execution_seconds_upper_bound": upper,
              "charged_seconds": budget["charged_seconds"] + upper,
              "remaining_seconds": max(0., budget["remaining_seconds"] - upper),
              "reserved_epochs": reserved["reserved_epochs"], "settlement_performed": False,
              "publication_authorized": False,
              "pending_checks": ["selected_checkpoint_numerical_restore", "separate_delivery_recovery_admission"]}
    saved = record["run"].get("tpe_export_settlement")
    if saved is not None and saved != {**report, "settlement_performed": True}:
        raise ValueError("interrupted export differs from protected settlement")
    return report


def inspect_uncommitted_export(repository, request, order, *, cancellation_token=None):
    """Verify files under an executing DB claim without promoting commit status."""
    return inspect_export_settlement(repository, request, order,
                                     cancellation_token=cancellation_token, _uncommitted=True)


def settle_export_supervision(repository, request, order, *, cancellation_token=None,
                              interrupted=False, uncommitted=False):
    """Persist verified supervisor accounting once; never mark Run successful."""
    if type(interrupted) is not bool or type(uncommitted) is not bool or (interrupted and uncommitted):
        raise ValueError("export settlement modes must be mutually exclusive booleans")
    inspector = inspect_interrupted_export if interrupted else inspect_uncommitted_export if uncommitted else inspect_export_settlement
    return _settle_export_supervision(repository, request, order, inspector, cancellation_token)


def inspect_multi_uncommitted_export(repository, request, order, *, cancellation_token=None):
    """Verify vector artifacts without upgrading an uncommitted database claim."""
    return _inspect_export_settlement(repository, request, order, cancellation_token=cancellation_token,
                                      _uncommitted=True, multi=True)


def settle_multi_export_supervision(repository, request, order, *, cancellation_token=None,
                                    interrupted=False, uncommitted=False):
    """Persist vector-root accounting, never treat interrupted work as successful."""
    if type(interrupted) is not bool or type(uncommitted) is not bool or (interrupted and uncommitted):
        raise ValueError("export settlement modes must be mutually exclusive booleans")
    inspector = (inspect_multi_interrupted_export if interrupted else
                 inspect_multi_uncommitted_export if uncommitted else inspect_multi_export_settlement)
    return _settle_export_supervision(repository, request, order, inspector, cancellation_token)


def _settle_export_supervision(repository, request, order, inspector, cancellation_token):
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    authorities = (before,)
    supervised = "tpe_selection_settlement" in before["run"]
    if supervised:
        from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities

        authorities = capture_delivery_authorities(repository, before)
    report = inspector(repository, request, order, cancellation_token=cancellation_token)
    saved = {**report, "settlement_performed": True}
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_before_export_settlement")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if supervised and inspector(repository, request, order, cancellation_token=cancellation_token) != report:
            raise ValueError("selection export settlement changed before commit")
        existing = before["run"].get("tpe_export_settlement")
        if existing is not None:
            if existing != saved:
                raise ValueError("export settlement conflicts with committed receipt")
            return existing, True
        repository._upsert_run(connection, {**before["run"], "tpe_export_settlement": saved})
        if supervised and inspector(repository, request, order, cancellation_token=cancellation_token) != report:
            raise ValueError("selection export settlement evidence changed during commit")
    return saved, False
