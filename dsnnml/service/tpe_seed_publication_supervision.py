"""Owned publication process evidence bound to an already settled export."""

import copy
import hashlib
import os

from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT
from dsnnml.service.tpe_publication import _targets
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_settlement import EXPORT_SETTLEMENT_FIELD, PUBLICATION_FIELD
from dsnnml.service.tpe_supervision import _binding, _validate_stop


def publication_binding(request, order, bill):
    root, binding = _binding(request, order, seeded=True)
    if (not isinstance(bill, dict) or bill.get("version") != "seeded-tpe-export-settlement-v1"
            or bill.get("phase") != "exported" or bill.get("terminal_phase") != "exported"
            or bill.get("run_id") != request.runtime.run_id or bill.get("settlement_performed") is not True):
        raise ValueError("seeded publication supervision requires settled committed export")
    return root, {**binding, "version": "seeded-tpe-publication-supervision-v1",
                  "source_bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest()}


class SeededPublicationStopRecorder:
    """Trusted process-owner hooks; no client-supplied stop observations."""
    def __init__(self, repository, request, order, bill):
        self.repository = repository
        self.request, self.order, self.bill = copy.deepcopy((request, order, bill))
        self.root, self.binding = publication_binding(self.request, self.order, self.bill)
        record = repository.get_run_with_order(request.runtime.run_id)
        self.authorities = capture_seeded_retry_chain(repository, self.root.parent, record["run"]["source_job_id"],
                                                  request.runtime.run_id, _contract=SEEDED_CONTRACT)
        if (self.authorities[-1] != record or record["order"] != order
                or record["run"].get(EXPORT_SETTLEMENT_FIELD) != bill or PUBLICATION_FIELD in record["run"]):
            raise ValueError("seeded publication source differs or is consumed")
        self.armed = self.recorded = False

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.repository._assert_authority(connection, self.authorities)
            paths = [*_targets(self.root).values(), self.root / "card.json", self.root / "seeded-tpe-publication.json",
                     self.root / "seeded-tpe-publication-exit.json"]
            if (self.armed or self.recorded or any(os.path.lexists(path) or path.resolve() != path for path in paths)
                    or publication_binding(self.request, self.order, self.bill) != (self.root, self.binding)):
                raise ValueError("seeded publication start consumed, redirected or target exists")
            _publish(self.root / "seeded-tpe-publication-source.json", self.bill)
            _publish(self.root / "seeded-tpe-publication-start.json", self.binding)
            self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("seeded publication stop requires its armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped)
        if (_decode(_read(self.root / "seeded-tpe-publication-source.json")) != self.bill
                or _decode(_read(self.root / "seeded-tpe-publication-start.json")) != self.binding):
            raise ValueError("seeded publication start evidence changed")
        _publish(self.root / "seeded-tpe-publication-exit.json",
                 dict(binding=self.binding, stopped=stopped, run_success_authorized=False))
        self.recorded = True


def inspect_seeded_publication_stopped(request, order, bill):
    root, binding = publication_binding(request, order, bill)
    paths = [root / ("seeded-tpe-publication-" + name + ".json") for name in ("source", "start", "exit")]
    raws = [_read(path) for path in paths]
    source, start, receipt = [_decode(raw) for raw in raws]
    if (source != bill or start != binding or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "run_success_authorized"}
            or receipt["binding"] != binding or receipt["run_success_authorized"] is not False):
        raise ValueError("seeded publication stop differs from settled export")
    _validate_stop(receipt["stopped"])
    if [_read(path) for path in paths] != raws:
        raise ValueError("seeded publication stop changed during inspection")
    return dict(tree_exit_status="observed_empty_owned_job", source_bill_sha256=binding["source_bill_sha256"],
                receipt_sha256=hashlib.sha256(raws[-1]).hexdigest(),
                elapsed_seconds_upper_bound=receipt["stopped"]["elapsed_seconds"],
                exitcode=receipt["stopped"]["tree"]["exitcode"], timed_out=receipt["stopped"]["timed_out"],
                run_success_authorized=False)
