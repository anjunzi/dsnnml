"""Trusted recovery-export owner receipts, not publication or settlement approval."""

import copy
import hashlib
import os

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_delivery_audit import (
    reuse_delivery_settlement,
    reuse_multi_delivery_settlement,
)
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_delivery_recovery import FIELD
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT
from dsnnml.service.tpe_supervision import _binding, _validate_stop

SNAPSHOT = "tpe-recovery-export-prepared.json"
INTENT = "tpe-recovery-export-start.json"
STOP = "tpe-recovery-export-exit.json"


def _recovery_binding(request, order, prepared, *, _multi=False):
    root, binding = _binding(request, order, multi=_multi)
    if (not isinstance(prepared, dict) or prepared.get("phase") != "prepared"
            or prepared.get("child_run_id") != request.runtime.run_id
            or prepared.get("recovery_authorized") is not False):
        raise ValueError("recovery export supervision requires its original prepared state")
    version = "tpe-multi-recovery-export-supervision-v1" if _multi else "tpe-recovery-export-supervision-v1"
    return root, {**binding, "version": version,
                  "prepared_sha256": hashlib.sha256(_bytes(prepared)).hexdigest()}


class TPERecoveryExportStopRecorder:
    """Use only with the owner holding real NodeProcessExecutor process/Job handles."""

    _multi = False

    def __init__(self, repository, request, order, prepared):
        self.repository = repository
        self.request, self.order, self.prepared = copy.deepcopy((request, order, prepared))
        self.root, self.binding = _recovery_binding(self.request, self.order, self.prepared, _multi=self._multi)
        self.authorities = (capture_delivery_authorities(
            repository, repository.get_run_with_order(request.runtime.run_id), _contract=MULTI_CONTRACT)
            if self._multi else None)
        self.armed = self.recorded = False

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._arm()

    def _arm(self):
        from dsnnml.service.tpe_delivery_preparation_supervision import _preparation_budget_snapshot

        record = self.repository.get_run_with_order(self.request.runtime.run_id)
        if (self.armed or self.recorded or not isinstance(record, dict) or record["order"] != self.order
                or record["run"].get("status") != "running" or record["run"].get(FIELD) != self.prepared
                or record["run"].get("source_job_id") != self.prepared.get("source_run_id")
                or record["run"].get("internal_execution_contract") != (MULTI_CONTRACT if self._multi else CONTRACT)
                or _recovery_binding(self.request, self.order, self.prepared, _multi=self._multi) != (self.root, self.binding)
                or any(os.path.lexists(self.root / name) for name in (
                    STOP, "tpe-delivery-recovery/execution-prepared.json", "tpe-delivery-recovery/execution-terminal.json"))):
            raise ValueError("recovery export supervision requires its unused protected preparation")
        if self._multi:
            check_delivery_authorities(self.repository, self.authorities)
        budget = _preparation_budget_snapshot(self.root, record["run"], self.prepared)
        if budget["remaining_seconds"] <= 0:
            raise ValueError("recovery export supervision has no remaining effective budget")
        _publish(self.root / SNAPSHOT, self.prepared)
        _publish(self.root / INTENT, self.binding)
        self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("recovery export stop requires its armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped, binding=self.binding, root=self.root)
        if (_decode(_read(self.root / SNAPSHOT)) != self.prepared or _decode(_read(self.root / INTENT)) != self.binding):
            raise ValueError("recovery export intent or preparation changed")
        _publish(self.root / STOP, {"binding": self.binding, "stopped": stopped, "publication_authorized": False})
        self.recorded = True


class MultiTPERecoveryExportStopRecorder(TPERecoveryExportStopRecorder):
    """Vector owner receipt; starting does not authorize export or publication."""

    _multi = True


def inspect_multi_recovery_export_stopped(request, order, prepared):
    return inspect_recovery_export_stopped(request, order, prepared, _multi=True)


def inspect_recovery_export_stopped(request, order, prepared, *, _multi=False):
    """Read stable request-bound owner observation, never infer success from exit alone."""
    root, binding = _recovery_binding(request, order, prepared, _multi=_multi)
    paths = [root / name for name in (SNAPSHOT, INTENT, STOP)]
    raw = [_read(path) for path in paths]
    receipt = _decode(raw[2])
    if (_decode(raw[0]) != prepared or _decode(raw[1]) != binding or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "publication_authorized"}
            or receipt["binding"] != binding or receipt["publication_authorized"] is not False):
        raise ValueError("recovery export stopped evidence differs from prepared request")
    _validate_stop(receipt["stopped"], binding=binding, root=root)
    if [_read(path) for path in paths] != raw:
        raise ValueError("recovery export stopped evidence changed")
    return {"tree_exit_status": "observed_empty_owned_job", "publication_authorized": False,
            "prepared_sha256": binding["prepared_sha256"], "receipt_sha256": hashlib.sha256(raw[2]).hexdigest(),
            "elapsed_seconds_upper_bound": receipt["stopped"]["elapsed_seconds"],
            "exitcode": receipt["stopped"]["tree"]["exitcode"], "timed_out": receipt["stopped"]["timed_out"]}


def load_multi_recovery_export_prepared(repository, request, order):
    return load_recovery_export_prepared(repository, request, order, _multi=True)


def load_recovery_export_prepared(repository, request, order, *, _multi=False):
    """Reload the original preparation bound to current protected execution state."""
    root, _ = _binding(request, order, multi=_multi)
    raw, intent = _read(root / SNAPSHOT), _read(root / INTENT)
    prepared = _decode(raw)
    _, binding = _recovery_binding(request, order, prepared, _multi=_multi)
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    if (not isinstance(before, dict) or before["order"] != order or _decode(intent) != binding
            or before["run"].get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)
            or not isinstance(before["run"].get(FIELD), dict)):
        raise ValueError("recovery export preparation lacks protected request binding")
    current = before["run"][FIELD]
    phase = current.get("phase")
    terminal_raw = None
    terminal_path = root / "tpe-delivery-recovery/execution-terminal.json"
    if phase in {"prepared", "executing"}:
        expected = {**prepared, "phase": phase}
    elif phase in {"exported", "failed", "canceled"}:
        terminal_raw = _read(terminal_path)
        terminal = _decode(terminal_raw)
        if (not isinstance(terminal, dict) or terminal.get("version") != "tpe-delivery-recovery-terminal-v1"
                or terminal.get("phase") != phase or terminal.get("child_run_id") != request.runtime.run_id
                or terminal.get("source_run_id") != prepared.get("source_run_id")
                or terminal.get("prepared_sha256") != binding["prepared_sha256"]):
            raise ValueError("recovery export terminal differs from original preparation")
        expected = {**prepared, **terminal}
    else:
        raise ValueError("unsupported recovery export execution state")
    if (current != expected or repository.get_run_with_order(request.runtime.run_id) != before
            or _read(root / SNAPSHOT) != raw or _read(root / INTENT) != intent
            or (terminal_raw is not None and _read(terminal_path) != terminal_raw)):
        raise ValueError("recovery export preparation differs from protected state or changed")
    return prepared


@reuse_delivery_settlement
def inspect_recovery_export_settlement(repository, request, order, *, mode="complete", cancellation_token=None):
    return _inspect_recovery_export_settlement(repository, request, order, mode=mode,
                                               cancellation_token=cancellation_token, multi=False)


@reuse_multi_delivery_settlement
def inspect_multi_recovery_export_settlement(repository, request, order, *, mode="complete", cancellation_token=None):
    return _inspect_recovery_export_settlement(repository, request, order, mode=mode,
                                               cancellation_token=cancellation_token, multi=True)


def _inspect_recovery_export_settlement(repository, request, order, *, mode, cancellation_token, multi):
    """Revalidate numerics/artifacts and actual stopped cost; never approve publication."""
    from dsnnml.service.cnn_execution import _sha256
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        _preparation_budget_snapshot,
        load_delivery_preparation_budget,
        load_multi_delivery_preparation_budget,
    )
    from dsnnml.service.tpe_delivery_recovery import (
        _load_prepared_delivery_recovery,
        load_multi_delivery_execution_prepared,
    )
    from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order, prepare_tpe_order

    load = load_multi_recovery_export_prepared if multi else load_recovery_export_prepared
    budget_reader = load_multi_delivery_preparation_budget if multi else load_delivery_preparation_budget
    stop_reader = inspect_multi_recovery_export_stopped if multi else inspect_recovery_export_stopped
    if mode not in ("complete", "interrupted", "uncommitted"):
        raise ValueError("recovery export settlement mode must be complete, interrupted or uncommitted")
    prepared = load(repository, request, order)
    root, binding = _recovery_binding(request, order, prepared, _multi=multi)
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    source_before = copy.deepcopy(repository.get_run_with_order(prepared["source_run_id"]))
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if multi else CONTRACT)
    if len(authorities) < 2 or authorities[-2] != source_before:
        raise ValueError("recovery export source authority changed")
    budget = _preparation_budget_snapshot(root, before["run"], prepared)
    if budget is not prepared:
        budget = budget_reader(repository, request, order, prepared, cancellation_token=cancellation_token)
    stopped = stop_reader(request, order, prepared)
    start_path, terminal_path = root / "tpe-delivery-recovery/execution-prepared.json", root / "tpe-delivery-recovery/execution-terminal.json"
    start = _read(start_path)
    if _decode(start) != prepared:
        raise ValueError("recovery export start differs from supervised preparation")
    current = before["run"][FIELD]
    raw, terminal, artifacts, elapsed = None, None, None, None
    if mode == "interrupted":
        if current != {**prepared, "phase": "executing"} or os.path.lexists(terminal_path):
            raise ValueError("interrupted recovery export requires an open execution without terminal")
        phase = "interrupted"
    else:
        raw = _read(terminal_path)
        terminal = _decode(raw)
        keys = {"version", "source_run_id", "child_run_id", "phase", "prepared_sha256", "execution_elapsed_seconds",
                "charged_seconds", "remaining_seconds", "reserved_epochs", "artifacts", "error_type", "publication_authorized"}
        if (not isinstance(terminal, dict) or set(terminal) != keys
                or terminal["version"] != "tpe-delivery-recovery-terminal-v1"
                or terminal["source_run_id"] != prepared["source_run_id"] or terminal["child_run_id"] != request.runtime.run_id
                or terminal["prepared_sha256"] != binding["prepared_sha256"] or terminal["publication_authorized"] is not False
                or current != ({**prepared, "phase": "executing"} if mode == "uncommitted" else {**prepared, **terminal})):
            raise ValueError("recovery export terminal differs from protected preparation")
        elapsed = terminal["execution_elapsed_seconds"]
        if (not all(_seconds(terminal[key]) for key in ("execution_elapsed_seconds", "charged_seconds", "remaining_seconds"))
                or terminal["charged_seconds"] != budget["charged_seconds"] + elapsed
                or terminal["remaining_seconds"] != max(0., budget["remaining_seconds"] - elapsed)
                or type(terminal["reserved_epochs"]) is not int or terminal["reserved_epochs"] != prepared["reserved_epochs"]
                or elapsed > stopped["elapsed_seconds_upper_bound"]):
            raise ValueError("recovery export time or epoch accounting differs")
        phase, artifacts = terminal["phase"], terminal["artifacts"]
        if phase == "exported":
            if (terminal["error_type"] is not None or elapsed >= budget["remaining_seconds"]
                    or (mode == "complete" and (stopped["exitcode"] != 0 or stopped["timed_out"]))):
                raise ValueError("recovery export success conflicts with owned worker outcome")
        elif phase not in {"failed", "canceled"} or not isinstance(terminal["error_type"], str) or not terminal["error_type"]:
            raise ValueError("invalid recovery export terminal outcome")

    def verify_preparation():
        actual = (load_multi_delivery_execution_prepared(repository, root.parent, prepared["source_run_id"],
                    request.runtime.run_id, cancellation_token=cancellation_token) if multi else
                  _load_prepared_delivery_recovery(repository, root.parent, prepared["source_run_id"], request.runtime.run_id,
                    cancellation_token=cancellation_token, executing=mode != "complete", terminal=mode == "complete", _historical=True))
        if actual != prepared:
            raise ValueError("recovery export preparation changed")

    verify_preparation()
    selected = prepared["evidence"]["selection"]
    number = selected["selected_trial"]
    expected_paths = {"model": f"tpe-delivery-recovery/trial-{number:03d}/onnx/blackbox_step.onnx",
                      "checkpoint": f"tpe-delivery-recovery/trial-{number:03d}/cnn/cnn_field.pt",
                      "report": "tpe-delivery-recovery/report.json", "base_card": "tpe-delivery-recovery/card.json"}
    compiled = (prepare_multi_tpe_order if multi else prepare_tpe_order)(order, root, request.runtime.run_id)
    context = compiled["context"]
    context.cancellation_token = cancellation_token
    if mode != "interrupted" and (not isinstance(artifacts, dict) or set(artifacts) != (set(expected_paths) if phase == "exported" else set())):
        raise ValueError("recovery export artifact manifest differs from outcome")

    def verify_artifacts():
        for name, item in (artifacts or {}).items():
            if not isinstance(item, dict) or set(item) != {"path", "sha256"} or item["path"] != expected_paths[name]:
                raise ValueError("recovery export artifact path differs")
            path = root / item["path"]
            if (path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > 1024 ** 3
                    or _sha256(path, context) != item["sha256"]):
                raise ValueError("recovery export artifact bytes differ")

    verify_artifacts()
    if phase == "exported":
        for name in ("report", "base_card"):
            document = _decode(_read(root / artifacts[name]["path"]))
            training = document.get("training", {})
            hpo = training.get("hpo", {})
            expected_mse = selected["selection_values"]["validation_standardized_mse"] if multi else selected["selection_value"]
            if (training.get("best_val_loss") != expected_mse or hpo.get("selected_trial") != number
                    or hpo.get("search_identity") != selected["identity"] or hpo.get("journal_sha256") != selected["journal_sha256"]
                    or hpo.get("test_used_for_selection") is not False):
                raise ValueError("recovery export report differs from verified selection")
            if multi and (hpo.get("strategy") != "finite_tpe_multi_objective" or hpo.get("spec") != compiled["spec"]
                          or any(hpo.get(key) != selected[key] for key in (
                              "objectives", "directions", "selection", "selection_values",
                              "pareto_trials", "candidate_groups", "tie_break"))):
                raise ValueError("recovery export multi-objective report differs from verified selection")
    verify_preparation()
    verify_artifacts()
    if budget is not prepared and budget_reader(repository, request, order, prepared,
            cancellation_token=cancellation_token) != budget:
        raise ValueError("recovery export effective preparation budget changed")
    if (repository.get_run_with_order(request.runtime.run_id) != before
            or repository.get_run_with_order(prepared["source_run_id"]) != source_before
            or load(repository, request, order) != prepared
            or stop_reader(request, order, prepared) != stopped or _read(start_path) != start
            or (raw is None and os.path.lexists(terminal_path)) or (raw is not None and _read(terminal_path) != raw)):
        raise ValueError("recovery export settlement evidence changed")
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    upper = stopped["elapsed_seconds_upper_bound"]
    report = {"version": "tpe-recovery-export-settlement-v1", "source_run_id": prepared["source_run_id"],
              "child_run_id": request.runtime.run_id, "phase": "commit_uncertain" if mode == "uncommitted" else phase,
              "terminal_phase": terminal["phase"] if terminal else None, "prepared_sha256": binding["prepared_sha256"],
              "terminal_sha256": hashlib.sha256(raw).hexdigest() if raw is not None else None,
              "stopped_receipt_sha256": stopped["receipt_sha256"], "artifacts": artifacts,
              "execution_seconds_observed": elapsed, "execution_seconds_upper_bound": upper,
              "charged_seconds": budget["charged_seconds"] + upper, "remaining_seconds": max(0., budget["remaining_seconds"] - upper),
              "reserved_epochs": prepared["reserved_epochs"], "settlement_performed": False, "publication_authorized": False}
    stored = before["run"].get("tpe_recovery_export_settlement")
    if stored is not None and stored != {**report, "settlement_performed": True}:
        raise ValueError("recovery export settlement conflicts with protected bill")
    return report


def settle_multi_recovery_export_supervision(repository, request, order, *, mode="complete", cancellation_token=None):
    return settle_recovery_export_supervision(repository, request, order, mode=mode,
                                              cancellation_token=cancellation_token, _multi=True)


def settle_recovery_export_supervision(repository, request, order, *, mode="complete", cancellation_token=None, _multi=False):
    """Persist an explicit outcome once; no publication or retry permission."""
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    report = (inspect_multi_recovery_export_settlement if _multi else inspect_recovery_export_settlement)(
        repository, request, order, mode=mode, cancellation_token=cancellation_token)
    saved = {**report, "settlement_performed": True}
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_before_recovery_export_settlement")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        existing = before["run"].get("tpe_recovery_export_settlement")
        if existing is not None:
            if existing != saved:
                raise ValueError("recovery export settlement conflicts with committed bill")
            return existing, True
        repository._upsert_run(connection, {**before["run"], "tpe_recovery_export_settlement": saved})
    return saved, False

