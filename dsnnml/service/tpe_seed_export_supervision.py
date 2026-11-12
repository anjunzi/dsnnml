"""Owned fixed-seed export stop evidence, not final artifact approval."""

import copy
import hashlib
import os

from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_settlement import DELIVERY_FIELD
from dsnnml.service.tpe_supervision import _binding, _validate_stop


def export_binding(request, order, reserved):
    root, binding = _binding(request, order, seeded=True)
    if (not isinstance(reserved, dict) or reserved.get("phase") != "reserved"
            or reserved.get("run_id") != request.runtime.run_id or reserved.get("delivery_authorized") is not False):
        raise ValueError("seeded export requires original reserved delivery")
    return root, {**binding, "version": "seeded-tpe-export-supervision-v1",
                  "reservation_sha256": hashlib.sha256(_bytes(reserved)).hexdigest()}


class SeededExportStopRecorder:
    """Only the supervisor owning actual process/Job handles invokes these hooks."""
    def __init__(self, repository, request, order, reserved):
        self.repository = repository
        self.request, self.order, self.reserved = copy.deepcopy((request, order, reserved))
        self.root, self.binding = export_binding(self.request, self.order, self.reserved)
        record = repository.get_run_with_order(request.runtime.run_id)
        self.authorities = capture_seeded_retry_chain(repository, self.root.parent, record["run"]["source_job_id"],
                                                  request.runtime.run_id, _contract=SEEDED_CONTRACT)
        if (self.authorities[-1] != record or record["order"] != order
                or record["run"].get(DELIVERY_FIELD) != reserved):
            raise ValueError("seeded export reservation differs from owning Run")
        self.armed = self.recorded = False

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.repository._assert_authority(connection, self.authorities)
            if (self.armed or self.recorded
                    or export_binding(self.request, self.order, self.reserved) != (self.root, self.binding)
                    or os.path.lexists(self.root / "seeded-tpe-delivery")
                    or os.path.lexists(self.root / "seeded-tpe-export-exit.json")):
                raise ValueError("seeded export start is already consumed or changed")
            _publish(self.root / "seeded-tpe-export-reserved.json", self.reserved)
            _publish(self.root / "seeded-tpe-export-start.json", self.binding)
            self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("seeded export stop requires its armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped)
        if (_decode(_read(self.root / "seeded-tpe-export-reserved.json")) != self.reserved
                or _decode(_read(self.root / "seeded-tpe-export-start.json")) != self.binding):
            raise ValueError("seeded export startup evidence changed")
        _publish(self.root / "seeded-tpe-export-exit.json",
                 dict(binding=self.binding, stopped=stopped, publication_authorized=False))
        self.recorded = True


def inspect_seeded_export_stopped(request, order, reserved):
    root, binding = export_binding(request, order, reserved)
    paths = [root / ("seeded-tpe-export-" + name + ".json") for name in ("reserved", "start", "exit")]
    raw = [_read(path) for path in paths]
    saved, started, receipt = [_decode(value) for value in raw]
    if (saved != reserved or started != binding or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "publication_authorized"}
            or receipt["binding"] != binding or receipt["publication_authorized"] is not False):
        raise ValueError("seeded export stopped evidence differs from reservation")
    _validate_stop(receipt["stopped"])
    if [_read(path) for path in paths] != raw:
        raise ValueError("seeded export evidence changed during inspection")
    return dict(tree_exit_status="observed_empty_owned_job", reservation_sha256=binding["reservation_sha256"],
                receipt_sha256=hashlib.sha256(raw[-1]).hexdigest(),
                elapsed_seconds_upper_bound=receipt["stopped"]["elapsed_seconds"],
                exitcode=receipt["stopped"]["tree"]["exitcode"], timed_out=receipt["stopped"]["timed_out"],
                publication_authorized=False)
