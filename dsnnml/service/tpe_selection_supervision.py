"""Original Linux selection-owner evidence; not a settlement or retry permit.

The ordinary controllers do not use this stage until cost settlement and all
recovery windows are qualified. Never reconstruct an owner from saved files.
"""
import copy
import hashlib
import os
import sys

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_delivery_reservation import FIELD, _delivery_source
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import CONTRACT
from dsnnml.service.tpe_supervision import _binding, _validate_stop


def _paths(root):
    return tuple(root / name for name in (
        "tpe-selection-baseline.json", "tpe-selection-start.json", "tpe-selection-exit.json"))


def _selection_binding(request, order, baseline):
    if not sys.platform.startswith("linux"):
        raise ValueError("selection supervision is private Linux scalar CPU only")
    root, binding = _binding(request, order)
    if (type(baseline) is not dict or set(baseline) != {"version", "run_id", "authorities", "source"}
            or baseline["version"] != "tpe-selection-baseline-v1" or baseline["run_id"] != root.name
            or type(baseline["authorities"]) is not list or not baseline["authorities"]
            or type(baseline["source"]) is not dict):
        raise ValueError("selection supervision lacks its original baseline")
    return root, {**binding, "version": "tpe-selection-supervision-v1",
                  "baseline_sha256": hashlib.sha256(_bytes(baseline)).hexdigest()}


def _capture(repository, request, order):
    root, _ = _binding(request, order)
    before = repository.get_run_with_order(root.name)
    if (not sys.platform.startswith("linux") or type(before) is not dict or before["order"] != order
            or before["run"].get("status") != "running" or before["run"].get("device") != "cpu"
            or before["run"].get("internal_execution_contract") != CONTRACT
            or any(key in before["run"] for key in (FIELD, "tpe_delivery_recovery", "tpe_export_settlement",
                   "tpe_publication", "tpe_publication_settlement", "tpe_selection_settlement", "tpe_completion"))):
        raise ValueError("selection supervision requires unclaimed completed training")
    authorities = capture_delivery_authorities(repository, before)
    _, source = _delivery_source(repository, root.parent, root.name, None)
    if (source.get("phase") != "trials_completed" or not _seconds(source.get("remaining_seconds"))
            or source["remaining_seconds"] <= 0):
        raise ValueError("selection supervision lacks completed training budget")
    check_delivery_authorities(repository, authorities)
    return {"version": "tpe-selection-baseline-v1", "run_id": root.name,
            "authorities": list(authorities), "source": source}


class TPESelectionStopRecorder:
    """Fresh owner callbacks only; files cannot mint stopped authority."""

    def __init__(self, repository, request, order):
        self.repository = repository
        self.request, self.order = copy.deepcopy((request, order))
        self.baseline = _capture(repository, self.request, self.order)
        self.root, self.binding = _selection_binding(self.request, self.order, self.baseline)
        self.armed = self.recorded = False

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if (self.armed or self.recorded or any(os.path.lexists(path) for path in _paths(self.root))
                    or _capture(self.repository, self.request, self.order) != self.baseline
                    or _selection_binding(self.request, self.order, self.baseline) != (self.root, self.binding)):
                raise ValueError("selection supervision cannot reuse or change its start")
            self.repository._assert_authority(connection, self.baseline["authorities"])
            _publish(_paths(self.root)[0], self.baseline)
            _publish(_paths(self.root)[1], self.binding)
            self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("selection stop requires its original armed owner")
        stopped = copy.deepcopy(stopped)
        if type(stopped) is not dict or "linux" not in stopped:
            raise ValueError("selection stop requires original Linux supervision")
        _validate_stop(stopped, binding=self.binding, root=self.root)
        if (_read(_paths(self.root)[0]) != _bytes(self.baseline)
                or _read(_paths(self.root)[1]) != _bytes(self.binding)):
            raise ValueError("selection start baseline changed")
        _publish(_paths(self.root)[2], {"binding": self.binding, "stopped": stopped, "recovery_authorized": False})
        self.recorded = True


def inspect_selection_stopped(repository, request, order):
    """Read exact original guardian evidence, without settling or authorizing."""
    from dsnnml.service.linux_tpe_binding import read_formal

    root, _ = _binding(request, order)
    paths = _paths(root)
    raw = [_read(path) for path in paths]
    baseline, start, receipt = [_decode(value) for value in raw]
    _, binding = _selection_binding(request, order, baseline)
    if (start != binding or raw[0] != _bytes(baseline) or raw[1] != _bytes(binding)
            or type(receipt) is not dict or set(receipt) != {"binding", "stopped", "recovery_authorized"}
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False):
        raise ValueError("selection stop differs from its original start")
    formal = read_formal(root, binding, paths[2].name)
    if formal != receipt:
        raise ValueError("selection formal receipt changed")
    before = repository.get_run_with_order(root.name)
    authorities = capture_delivery_authorities(repository, before)
    original = baseline["authorities"]
    current_run = {key: value for key, value in before["run"].items() if key != FIELD}
    if (list(authorities[:-1]) != original[:-1] or before["order"] != order
            or original[-1] != {"order": order, "run": current_run}
            or current_run.get("status") != "running"):
        raise ValueError("selection source or ancestor authority changed")
    _, source = _delivery_source(repository, root.parent, root.name, None)
    if source != baseline["source"]:
        raise ValueError("selection completed training evidence changed")
    stopped = receipt["stopped"]
    check_delivery_authorities(repository, authorities)
    if ([_read(path) for path in paths] != raw or read_formal(root, binding, paths[2].name) != formal
            or _delivery_source(repository, root.parent, root.name, None)[1] != source):
        raise ValueError("selection stopped evidence changed during inspection")
    return {"version": "tpe-selection-stop-evidence-v1", "run_id": root.name,
            "baseline_sha256": binding["baseline_sha256"], "receipt_sha256": hashlib.sha256(raw[2]).hexdigest(),
            "source_sha256": hashlib.sha256(_bytes(source)).hexdigest(),
            "elapsed_seconds_upper_bound": stopped["elapsed_seconds"],
            "exitcode": stopped["tree"]["exitcode"], "timed_out": stopped["timed_out"],
            "settlement_performed": False, "recovery_authorized": False,
            "pending_checks": ["selection_terminal_and_budget_settlement", "failure_closure", "retry_admission"]}
