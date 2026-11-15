"""Single-use local node delivery from a fully settled TPE export."""

import copy
import hashlib
import os
import shutil
from dataclasses import replace
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import _publish, _sha256, _staging_directory
from dsnnml.service.node_runner import NodeExecutionResult
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_cnn_execution import _publish as publish_json
from dsnnml.service.tpe_delivery_audit import audit_scope, authorities_are_guarded
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_export_supervision import (
    inspect_export_settlement,
    inspect_multi_export_settlement,
)
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_supervision import _binding, _validate_stop

FIELD = "tpe_publication"


def _source_bill(run):
    """Choose one protected export ledger; ambiguity cannot downgrade cost."""
    fields = [key for key in ("tpe_export_settlement", "tpe_recovery_export_settlement") if key in run]
    if len(fields) != 1:
        raise ValueError("publication requires exactly one protected export bill")
    bill = run[fields[0]]
    version = ("tpe-export-settlement-evidence-v1" if fields[0] == "tpe_export_settlement"
               else "tpe-recovery-export-settlement-v1")
    if not isinstance(bill, dict) or bill.get("version") != version:
        raise ValueError("publication export bill version differs from protected ledger")
    return bill


def _bill_run_id(bill):
    return bill.get("child_run_id" if bill.get("version") == "tpe-recovery-export-settlement-v1" else "run_id")


def _publication_authorities(repository, before, *, _multi=False):
    """Pin the child and, for recovered delivery, its direct source together."""
    if not isinstance(before, dict) or not isinstance(before.get("run"), dict):
        raise ValueError("publication authority is missing")
    if _multi:
        authorities = capture_delivery_authorities(repository, before, _contract=MULTI_CONTRACT)
        bill = before["run"].get("tpe_recovery_export_settlement")
        if bill is None:
            if len(authorities) != 1:
                training = before["run"].get("tpe_supervised_settlement")
                if (not isinstance(training, dict) or training.get("phase") != "trials_completed"
                        or training.get("settlement_performed") is not True
                        or training.get("recovery_authorized") is not False
                        or training.get("child_run_id") != before["run"]["job_id"]
                        or training.get("source_run_id") != authorities[-2]["run"]["job_id"]):
                    raise ValueError("multi-objective publication requires its bound completed training bill")
        elif (not isinstance(bill, dict) or len(authorities) < 2
              or bill.get("source_run_id") != before["run"].get("source_job_id")
              or bill.get("source_run_id") != authorities[-2]["run"]["job_id"]
              or bill.get("source_run_id") == before["run"]["job_id"]):
            raise ValueError("multi-objective publication recovery source binding invalid")
        return authorities
    bill = before["run"].get("tpe_recovery_export_settlement")
    if bill is None:
        if "tpe_selection_settlement" in before["run"]:
            return capture_delivery_authorities(repository, before)
        return (before,)
    source_id = bill.get("source_run_id") if isinstance(bill, dict) else None
    if (not isinstance(source_id, str) or not source_id or source_id == before["run"]["job_id"]
            or source_id != before["run"].get("source_job_id")):
        raise ValueError("publication recovery source binding invalid")
    return capture_delivery_authorities(repository, before)


def _check_authorities(repository, records):
    check_delivery_authorities(repository, records)


def _verify_source_bill(repository, request, order, bill, *, cancellation_token=None, _multi=False):
    if _multi:
        if bill.get("version") == "tpe-recovery-export-settlement-v1":
            from dsnnml.service.tpe_delivery_recovery_supervision import (
                inspect_multi_recovery_export_settlement,
            )

            evidence = inspect_multi_recovery_export_settlement(
                repository, request, order, cancellation_token=cancellation_token)
        elif bill.get("version") == "tpe-export-settlement-evidence-v1":
            evidence = inspect_multi_export_settlement(repository, request, order, cancellation_token=cancellation_token)
        else:
            raise ValueError("multi-objective publication requires a supported settled export bill")
    elif bill.get("version") == "tpe-recovery-export-settlement-v1":
        # Recovery itself audits publication of the parent; avoid an import cycle.
        from dsnnml.service.tpe_delivery_recovery_supervision import (
            inspect_recovery_export_settlement,
        )

        evidence = inspect_recovery_export_settlement(repository, request, order, cancellation_token=cancellation_token)
    else:
        evidence = inspect_export_settlement(repository, request, order, cancellation_token=cancellation_token)
    if {**evidence, "settlement_performed": True} != bill:
        raise ValueError("TPE publication source bill changed")


def _publication_binding(request, order, bill, *, _multi=False):
    root, binding = _binding(request, order, multi=_multi)
    if (not isinstance(bill, dict) or bill.get("phase") != "exported"
            or _bill_run_id(bill) != request.runtime.run_id or bill.get("settlement_performed") is not True):
        raise ValueError("publication supervision requires the settled complete export")
    return root, {**binding, "version": "tpe-multi-publication-supervision-v1" if _multi else "tpe-publication-supervision-v1",
                  "source_bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest()}


class TPEPublicationStopRecorder:
    """Trusted process-owner callbacks only; client JSON never proves a stop."""

    _multi = False

    def __init__(self, repository, request, order, bill):
        self.repository = repository
        self.request, self.order, self.bill = copy.deepcopy((request, order, bill))
        self.root, self.binding = _publication_binding(self.request, self.order, self.bill, _multi=self._multi)
        self.armed = self.recorded = False

    def arm(self):
        # Serialize the start intent with an owner's between-stage close.
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._arm()

    def _arm(self):
        before = self.repository.get_run_with_order(self.request.runtime.run_id)
        if (self.armed or self.recorded or not isinstance(before, dict) or before["order"] != self.order
                or before["run"].get("status") != "running"
                or before["run"].get("internal_execution_contract") != (MULTI_CONTRACT if self._multi else CONTRACT)
                or _source_bill(before["run"]) != self.bill or FIELD in before["run"]
                or _publication_binding(self.request, self.order, self.bill, _multi=self._multi) != (self.root, self.binding)
                or any(os.path.lexists(self.root / name) for name in (
                    "tpe-publication.json", "tpe-publication-supervised-exit.json"))):
            raise ValueError("publication supervision requires its unused settled export")
        if self._multi:
            _publication_authorities(self.repository, before, _multi=True)
        publish_json(self.root / "tpe-publication-source-bill.json", self.bill)
        publish_json(self.root / "tpe-publication-supervision-start.json", self.binding)
        self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("publication stop requires its armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped, binding=self.binding, root=self.root)
        if (_decode(_read(self.root / "tpe-publication-source-bill.json")) != self.bill
                or _decode(_read(self.root / "tpe-publication-supervision-start.json")) != self.binding):
            raise ValueError("publication supervision intent changed")
        publish_json(self.root / "tpe-publication-supervised-exit.json", {
            "binding": self.binding, "stopped": stopped, "run_success_authorized": False})
        self.recorded = True


class MultiTPEPublicationStopRecorder(TPEPublicationStopRecorder):
    """Vector publication owner; a stop is not a successful Run."""
    _multi = True


def inspect_multi_publication_stopped(repository, request, order, *, cancellation_token=None):
    return inspect_publication_stopped(repository, request, order, cancellation_token=cancellation_token, _multi=True)


def inspect_publication_stopped(repository, request, order, *, cancellation_token=None, _multi=False):
    """Audit owned stop and cumulative cost, without settling or promoting files."""
    root, _ = _binding(request, order, multi=_multi)
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    if (not isinstance(before, dict) or before["order"] != order
            or before["run"].get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)):
        raise ValueError("publication stop lacks current Run authority")
    bill = _source_bill(before["run"])
    authorities = _publication_authorities(repository, before, _multi=_multi)
    _, binding = _publication_binding(request, order, bill, _multi=_multi)
    paths = [root / name for name in ("tpe-publication-source-bill.json", "tpe-publication-supervision-start.json",
                                      "tpe-publication-supervised-exit.json")]
    raw = [_read(path) for path in paths]
    receipt = _decode(raw[2])
    if (_decode(raw[0]) != bill or _decode(raw[1]) != binding or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "run_success_authorized"}
            or receipt["binding"] != binding or receipt["run_success_authorized"] is not False):
        raise ValueError("publication stop evidence differs from settled source")
    _validate_stop(receipt["stopped"], binding=binding, root=root)
    _verify_source_bill(repository, request, order, bill, cancellation_token=cancellation_token, _multi=_multi)
    elapsed = receipt["stopped"]["elapsed_seconds"]
    if ([_read(path) for path in paths] != raw
            or repository.get_run_with_order(request.runtime.run_id) != before):
        raise ValueError("publication stop evidence changed during inspection")
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_publication_stopped")
    _check_authorities(repository, authorities)
    return {"version": "tpe-publication-stopped-v1", "run_id": request.runtime.run_id,
            "source_bill_sha256": binding["source_bill_sha256"],
            "receipt_sha256": hashlib.sha256(raw[2]).hexdigest(), "tree_exit_status": "observed_empty_owned_job",
            "exitcode": receipt["stopped"]["tree"]["exitcode"], "timed_out": receipt["stopped"]["timed_out"],
            "elapsed_seconds_upper_bound": elapsed, "charged_seconds": bill["charged_seconds"] + elapsed,
            "remaining_seconds": max(0., bill["remaining_seconds"] - elapsed), "reserved_epochs": bill["reserved_epochs"],
            "settlement_performed": False, "run_success_authorized": False}


def _targets(root):
    return {"model": root / "onnx/blackbox_step.onnx", "checkpoint": root / "cnn/cnn_field.pt",
            "report": root / "cnn/report.json", "base_card": root / "cnn/card.json"}


def _node_result(context, root, card):
    targets = _targets(root)
    output = ArtifactRef.from_local_file(f"{context.runtime.run_id}:{context.node_id}:predictions", targets["model"],
        kind="model", format="onnx", metadata={"component": context.component,
            "input_dim": card["extra"]["onnx_input_shape"][1], "output_dim": card["extra"]["onnx_output_shape"][1],
            "flatten_order": card["extra"]["flatten_order"]})
    from dsnnml.training.evaluation_contract import internal_metric_summary

    metrics = internal_metric_summary(card["evaluation"])
    summary = {**metrics, "component": context.component, "onnx_step_model": str(targets["model"]),
               "hpo": card["training"]["hpo"], "best_val_loss": card["training"]["best_val_loss"],
               "best_epoch": card["training"]["best_epoch"], "delivery_type": "grid_regression_model"}
    return NodeExecutionResult(metrics=metrics, artifacts={key: str(path) for key, path in targets.items()},
                               outputs={"summary": summary}, output_artifacts={"predictions": output})


def load_published_tpe_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Read a committed local delivery; never settle, repair or authorize Run success."""
    return _load_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token)


def load_published_multi_tpe_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Internal vector root local delivery read; no successful Run certification."""
    return _load_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token, _multi=True)


@audit_scope
def _load_delivery(repository, jobs_root, run_id, *, cancellation_token=None, uncommitted=False, _multi=False):
    from dsnnml.service.node_runner import NodeExecutionRequest

    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    publication, bill = run.get(FIELD), _source_bill(run)
    if (not isinstance(publication, dict) or publication.get("phase") != ("publishing" if uncommitted else "published")
            or not isinstance(bill, dict) or bill.get("phase") != "exported"
            or bill.get("settlement_performed") is not True
            or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)):
        raise ValueError("TPE publication requires a committed published receipt and export bill")
    root = Path(jobs_root).absolute() / run_id
    authorities = _publication_authorities(repository, before, _multi=_multi)
    compiler = prepare_multi_tpe_order if _multi else prepare_tpe_order
    context = compiler(before["order"], root, run_id)["context"]
    context = replace(context, cancellation_token=cancellation_token)
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)

    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_publication_reload")
        _check_authorities(repository, authorities)

    check()
    raw = _read(root / "tpe-publication.json")
    if uncommitted:
        claim = {"version": "tpe-publication-v1", "phase": "publishing", "run_id": run_id,
                 "source_bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest(), "run_success_authorized": False}
        if publication != claim:
            raise ValueError("TPE uncommitted publication claim differs")
        publication = _decode(raw)
    if _decode(raw) != publication:
        raise ValueError("TPE publication receipt differs from committed state")
    elapsed = publication.get("publication_elapsed_seconds")
    if not _seconds(elapsed) or elapsed > bill["remaining_seconds"]:
        raise ValueError("TPE publication elapsed time invalid")
    targets = _targets(root)
    artifacts = publication.get("artifacts")
    expected = {"version": "tpe-publication-v1", "phase": "published", "run_id": run_id,
                "source_bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest(), "run_success_authorized": False,
                "publication_elapsed_seconds": elapsed, "charged_seconds": bill["charged_seconds"] + elapsed,
                "remaining_seconds": max(0., bill["remaining_seconds"] - elapsed),
                "reserved_epochs": bill["reserved_epochs"], "artifacts": artifacts}
    if _bytes(publication) != _bytes(expected):
        raise ValueError("TPE publication accounting or binding invalid")

    def verify_files():
        check()
        actual = {}
        for name, path in {**targets, "root_card": root / "card.json"}.items():
            if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > 1024 ** 3:
                raise ValueError("TPE publication target outside owned path or byte bounds")
            actual[name] = {"path": path.relative_to(root).as_posix(), "sha256": _sha256(path, context)}
        if actual != artifacts:
            raise ValueError("TPE publication artifact bytes changed")

    verify_files()
    _verify_source_bill(repository, request, before["order"], bill, cancellation_token=cancellation_token, _multi=_multi)
    sources = {key: root / item["path"] for key, item in bill["artifacts"].items()}
    card = _decode(_read(sources["base_card"]))
    card["artifacts"].update(onnx_step_model=str(targets["model"]), checkpoint=str(targets["checkpoint"]),
                             report=str(targets["report"]))
    if (any(artifacts[key]["sha256"] != bill["artifacts"][key]["sha256"] for key in ("model", "checkpoint"))
            or _decode(_read(targets["report"])) != _decode(_read(sources["report"]))
            or _decode(_read(targets["base_card"])) != card or _decode(_read(root / "card.json")) != card):
        raise ValueError("TPE publication content differs from settled export")
    result = _node_result(context, root, card)
    verify_files()
    if _read(root / "tpe-publication.json") != raw:
        raise ValueError("TPE publication receipt changed during observation")
    check()
    return result


def inspect_multi_publication_settlement(repository, request, order, *, mode="published", cancellation_token=None):
    return inspect_publication_settlement(repository, request, order, mode=mode,
                                          cancellation_token=cancellation_token, _multi=True)


@audit_scope
def inspect_publication_settlement(repository, request, order, *, mode="published", cancellation_token=None, _multi=False):
    """Classify stopped publication explicitly; no retry or success admission."""
    if mode not in ("published", "interrupted", "uncommitted", "failed", "canceled"):
        raise ValueError("publication settlement mode must be published, interrupted, uncommitted, failed or canceled")
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    authorities = _publication_authorities(repository, before, _multi=_multi)
    inspect_stop = inspect_multi_publication_stopped if _multi else inspect_publication_stopped
    stopped = inspect_stop(repository, request, order, cancellation_token=cancellation_token)
    root = request.runtime.local_workspace().absolute()
    receipt_path = root / "tpe-publication.json"
    receipt = None
    error_type = None
    if mode in {"failed", "canceled"}:
        state = before["run"].get(FIELD)
        bill = _source_bill(before["run"])
        if not isinstance(state, dict):
            raise ValueError("failed publication requires protected failure accounting")
        elapsed, error_type = state.get("publication_elapsed_seconds"), state.get("error_type")
        if (not _seconds(elapsed) or elapsed > stopped["elapsed_seconds_upper_bound"]
                or not isinstance(error_type, str) or not error_type or len(error_type) > 256
                or type(state.get("artifacts_may_exist")) is not bool or os.path.lexists(receipt_path)):
            raise ValueError("failed publication accounting or receipt invalid")
        expected = {"version": "tpe-publication-v1", "phase": mode, "run_id": request.runtime.run_id,
                    "source_bill_sha256": stopped["source_bill_sha256"], "run_success_authorized": False,
                    "publication_elapsed_seconds": elapsed, "charged_seconds": bill["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., bill["remaining_seconds"] - elapsed), "reserved_epochs": bill["reserved_epochs"],
                    "artifacts_may_exist": state["artifacts_may_exist"], "error_type": error_type}
        if _bytes(state) != _bytes(expected):
            raise ValueError("failed publication accounting differs from source bill")
    elif mode == "interrupted":
        claim = {"version": "tpe-publication-v1", "phase": "publishing", "run_id": request.runtime.run_id,
                 "source_bill_sha256": stopped["source_bill_sha256"], "run_success_authorized": False}
        if before["run"].get(FIELD) != claim or os.path.lexists(receipt_path):
            raise ValueError("interrupted publication requires an open claim without receipt")
    else:
        receipt = _read(receipt_path)
        _load_delivery(repository, root.parent, request.runtime.run_id, cancellation_token=cancellation_token,
                       uncommitted=mode == "uncommitted", _multi=_multi)
        terminal = _decode(receipt)
        if terminal["publication_elapsed_seconds"] > stopped["elapsed_seconds_upper_bound"]:
            raise ValueError("publication time exceeds owned supervisor observation")
        if mode == "published" and (stopped["exitcode"] != 0 or stopped["timed_out"]):
            raise ValueError("published settlement requires a successful owned worker exit")
    if (repository.get_run_with_order(request.runtime.run_id) != before
            or inspect_stop(repository, request, order, cancellation_token=cancellation_token) != stopped
            or (receipt is None and os.path.lexists(receipt_path))
            or (receipt is not None and _read(receipt_path) != receipt)):
        raise ValueError("publication settlement evidence changed")
    _check_authorities(repository, authorities)
    report = {**stopped, "version": "tpe-publication-settlement-v1",
              "phase": "commit_uncertain" if mode == "uncommitted" else mode,
              "error_type": error_type,
              "publication_receipt_sha256": hashlib.sha256(receipt).hexdigest() if receipt is not None else None,
              "publication_state_sha256": hashlib.sha256(_bytes(before["run"][FIELD])).hexdigest()}
    stored = before["run"].get("tpe_publication_settlement")
    if stored is not None and stored != {**report, "settlement_performed": True}:
        raise ValueError("publication settlement conflicts with protected bill")
    return report


def settle_multi_publication_supervision(repository, request, order, *, mode="published", cancellation_token=None):
    return settle_publication_supervision(repository, request, order, mode=mode,
                                          cancellation_token=cancellation_token, _multi=True)


def settle_publication_supervision(repository, request, order, *, mode="published", cancellation_token=None, _multi=False):
    """Persist one verified bill atomically; repeated identical settlement is idempotent."""
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    authorities = _publication_authorities(repository, before, _multi=_multi)
    inspector = inspect_multi_publication_settlement if _multi else inspect_publication_settlement
    report = inspector(repository, request, order, mode=mode, cancellation_token=cancellation_token)
    saved = {**report, "settlement_performed": True}
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_before_publication_settlement")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        existing = before["run"].get("tpe_publication_settlement")
        if existing is not None:
            if existing != saved:
                raise ValueError("publication settlement conflicts with committed bill")
            return existing, True
        repository._upsert_run(connection, {**before["run"], "tpe_publication_settlement": saved})
    return saved, False


def publish_tpe_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Publish existing verified files without training/export or Run success.

    Requires a persisted complete export bill. One claim covers verification,
    staging and publication time. Failed/uncertain publication never silently
    overwrites or retries; a separate recovery owner must reconcile it.
    """
    return _publish_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token, multi=False)


def publish_multi_tpe_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Internal vector-root file publication; no deployment or Run success grant."""
    return _publish_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token, multi=True)


def _publish_delivery(repository, jobs_root, run_id, *, cancellation_token, multi):
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    bill = _source_bill(before["run"]) if isinstance(before, dict) else None
    if (not isinstance(bill, dict) or bill.get("phase") != "exported"
            or bill.get("settlement_performed") is not True or _bill_run_id(bill) != run_id
            or before["run"].get("status") != "running"
            or before["run"].get("internal_execution_contract") != (MULTI_CONTRACT if multi else CONTRACT)):
        raise ValueError("TPE publication requires a running Run with its settled complete export")
    token = _Deadline(bill["remaining_seconds"], cancellation_token)
    authorities = _publication_authorities(repository, before, _multi=multi)
    token.raise_if_requested("tpe_before_publication_claim")
    claim = {"version": "tpe-publication-v1", "phase": "publishing", "run_id": run_id,
             "source_bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest(), "run_success_authorized": False}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if FIELD in before["run"]:
            raise OrderConflictError("TPE publication opportunity already consumed")
        claimed = {**before, "run": {**before["run"], FIELD: claim}}
        repository._upsert_run(connection, claimed["run"])
    authorities = (*authorities[:-1], claimed)
    root = Path(jobs_root).absolute() / run_id
    attempted = receipt_written = False

    def check(point):
        token.raise_if_requested(point)
        _check_authorities(repository, authorities)

    class PublicationToken:
        def raise_if_requested(self, point):
            # Full snapshots already fence their ancestry on both sides.
            # Keep chunk-level cancellation/deadline polling without issuing
            # another complete ancestor query for every scanned chunk.
            # Lineage traversal/rechecks compare every record themselves;
            # avoid another whole-lineage query for each record's poll.
            if (point in {"tpe_delivery_audit_snapshot", "tpe_delivery_lineage", "tpe_delivery_lineage_recheck"}
                    or authorities_are_guarded(repository, authorities)):
                token.raise_if_requested(point)
            else:
                check(point)

    def settle(value):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], FIELD: value})

    try:
        from dsnnml.service.node_runner import NodeExecutionRequest

        compiler = prepare_multi_tpe_order if multi else prepare_tpe_order
        context = compiler(before["order"], root, run_id)["context"]
        context = replace(context, cancellation_token=PublicationToken())
        request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        def verify():
            check("tpe_publication_evidence")
            _verify_source_bill(repository, request, before["order"], bill,
                                cancellation_token=context.cancellation_token, _multi=multi)
        verify()
        targets = _targets(root)
        all_targets = [*targets.values(), root / "card.json", root / "tpe-publication.json"]
        if any(path.resolve() != path or os.path.lexists(path) for path in all_targets):
            raise ValueError("TPE publication will not overwrite existing or redirected targets")
        sources = {name: root / item["path"] for name, item in bill["artifacts"].items()}
        card, report = _decode(_read(sources["base_card"])), _decode(_read(sources["report"]))
        card["artifacts"].update(onnx_step_model=str(targets["model"]), checkpoint=str(targets["checkpoint"]),
                                  report=str(targets["report"]))
        with _staging_directory(root) as staging:
            for key, name in (("model", "model.onnx"), ("checkpoint", "checkpoint.pt")):
                check("tpe_publication_copy")
                shutil.copyfile(sources[key], staging / name)
                if _sha256(staging / name, context) != bill["artifacts"][key]["sha256"]:
                    raise ValueError("TPE publication staged bytes differ")
            for name, value in (("report.json", report), ("base-card.json", card), ("card.json", card)):
                publish_json(staging / name, value)
            verify()
            if any(os.path.lexists(path) for path in all_targets):
                raise ValueError("TPE publication target appeared during staging")
            attempted = True
            _publish([(staging / "model.onnx", targets["model"]), (staging / "checkpoint.pt", targets["checkpoint"]),
                      (staging / "report.json", targets["report"]), (staging / "base-card.json", targets["base_card"]),
                      (staging / "card.json", root / "card.json")], context)
        result = _node_result(context, root, card)
        artifacts = {name: {"path": path.relative_to(root).as_posix(), "sha256": _sha256(path, context)}
                     for name, path in {**targets, "root_card": root / "card.json"}.items()}
        check("tpe_before_publication_receipt")
        elapsed = token.elapsed()
        terminal = {**claim, "phase": "published", "publication_elapsed_seconds": elapsed,
                    "charged_seconds": bill["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., bill["remaining_seconds"] - elapsed),
                    "reserved_epochs": bill["reserved_epochs"], "artifacts": artifacts}
        publish_json(root / "tpe-publication.json", terminal)
        receipt_written = True
        settle(terminal)
        return result
    except Exception as error:
        try:
            if receipt_written:
                raise ValueError("published receipt exists but transaction is unconfirmed")
            elapsed = token.elapsed()
            settle({**claim, "phase": "canceled" if isinstance(error, CancellationRequested) else "failed", "publication_elapsed_seconds": elapsed,
                    "charged_seconds": bill["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., bill["remaining_seconds"] - elapsed),
                    "reserved_epochs": bill["reserved_epochs"], "artifacts_may_exist": attempted,
                    "error_type": type(error).__name__})
        except Exception as settlement_error:
            error.tpe_publication_settlement_error = str(settlement_error)[:1000]
        raise
