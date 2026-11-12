"""Owned seeded retry process hooks; stopped evidence alone is not success."""

import copy
import hashlib

from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD, capture_seeded_retry_chain
from dsnnml.service.tpe_supervision import _binding, _validate_stop


def _bound(request, order, prepared):
    root, binding = _binding(request, order, seeded=True)
    if (not isinstance(prepared, dict) or prepared.get("phase") != "prepared"
            or prepared.get("child_run_id") != request.runtime.run_id
            or not isinstance(prepared.get("source_run_id"), str)
            or prepared["source_run_id"] == request.runtime.run_id
            or prepared.get("recovery_authorized") is not False):
        raise ValueError("seeded retry supervision requires its prepared child")
    return root, {**binding, "version": "seeded-tpe-retry-supervision-v1",
                  "source_run_id": prepared["source_run_id"],
                  "prepared_sha256": hashlib.sha256(_bytes(prepared)).hexdigest()}


class SeededRetryStopRecorder:
    """Only the supervisor holding actual process/Job handles calls record."""
    def __init__(self, repository, request, order, prepared):
        self.repository = repository
        self.request, self.order, self.prepared = copy.deepcopy((request, order, prepared))
        self.root, self.binding = _bound(self.request, self.order, self.prepared)
        self.authorities = capture_seeded_retry_chain(repository, self.root.parent, prepared["source_run_id"],
            request.runtime.run_id)
        if (self.authorities[-1]["order"] != self.order
                or self.authorities[-1]["run"].get(SEED_RETRY_FIELD) != self.prepared):
            raise ValueError("seeded retry preparation differs from repository")
        self.armed = self.recorded = False

    def arm(self):
        if self.armed or self.recorded:
            raise ValueError("seeded retry owner already armed")
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.repository._assert_authority(connection, self.authorities)
            if _bound(self.request, self.order, self.prepared) != (self.root, self.binding):
                raise ValueError("seeded retry binding changed before spawn")
            if (self.root / "seeded-tpe-retry-exit.json").exists():
                raise ValueError("seeded retry exit already exists")
            _publish(self.root / "seeded-tpe-retry-prepared.json", self.prepared)
            _publish(self.root / "seeded-tpe-retry-start.json", self.binding)
            self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("seeded retry stop requires its armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped)
        if (_decode(_read(self.root / "seeded-tpe-retry-start.json")) != self.binding
                or _decode(_read(self.root / "seeded-tpe-retry-prepared.json")) != self.prepared):
            raise ValueError("seeded retry startup evidence changed")
        _publish(self.root / "seeded-tpe-retry-exit.json",
                 dict(binding=self.binding, stopped=stopped, recovery_authorized=False))
        self.recorded = True


def inspect_seeded_retry_stopped(request, order, prepared):
    """Check immutable request/preparation/stop pins, not terminal success."""
    root, binding = _bound(request, order, prepared)
    paths = [root / ("seeded-tpe-retry-" + name + ".json") for name in ("start", "prepared", "exit")]
    raws = [_read(path) for path in paths]
    start, saved, receipt = [_decode(raw) for raw in raws]
    if (start != binding or saved != prepared or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "recovery_authorized"}
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False):
        raise ValueError("seeded retry stop differs from prepared request")
    _validate_stop(receipt["stopped"])
    if [_read(path) for path in paths] != raws:
        raise ValueError("seeded retry stop changed during inspection")
    return dict(version="seeded-tpe-retry-stop-v1", prepared_sha256=binding["prepared_sha256"],
                receipt_sha256=hashlib.sha256(raws[-1]).hexdigest(),
                tree_exit_status="observed_empty_owned_job",
                elapsed_seconds_upper_bound=receipt["stopped"]["elapsed_seconds"],
                exitcode=receipt["stopped"]["tree"]["exitcode"],
                timed_out=receipt["stopped"]["timed_out"], recovery_authorized=False)
