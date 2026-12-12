"""Internal capability for a live maintainer-enrolled service; never HTTP input."""
import os
import sys
import time
import uuid
from pathlib import Path

from cryptography.exceptions import InvalidSignature

from dsnnml.service.maintainer_protocol import MARKER, atomic, digest, read, request
from dsnnml.service.pod_process_identity import capture_pod_process, observe_pod_process
from dsnnml.service.sensitivity_owner_lock import AnalysisOwnerLock

FIELD = "maintainer_launch"


def proof_binding(record):
    """Exclude restart status/timestamps, never immutable order/launch evidence."""
    from dsnnml.service.ordinary_process_authority import CLAIM, _binding
    from dsnnml.service.ordinary_process_authority import FIELD as AUTHORITY
    run = record["run"]
    return digest(dict(run_binding=_binding(run, record["order"]), authority=run.get(AUTHORITY),
                       retry_claim=run.get(CLAIM), launch=run.get(FIELD)))


class MaintainerSession:
    def __init__(self, jobs, public, pin):
        if sys.platform != "linux" or os.getpid() != 1:
            raise ValueError("maintainer service must be PID 1 in its enrolled Linux container")
        self.jobs, self.public = Path(jobs).absolute(), Path(public).absolute()
        if self.jobs.resolve() != self.jobs or self.public.resolve() != self.public:
            raise ValueError("redirected maintainer service storage")
        self.pin = pin
        self.marker = read(self.jobs / MARKER)
        if self.marker.get("public_key_sha256") != pin:
            raise ValueError("store key differs from the maintainer-configured key pin")
        self.lock = AnalysisOwnerLock(self.jobs / ".maintainer-owner.lock")
        self.launch = None
        try:
            self.bootstrap = dict(store_id=self.marker["store_id"], nonce=uuid.uuid4().hex,
                                  owner=capture_pod_process(1))
            atomic(self.jobs / ".maintainer-start.json", self.bootstrap)
            for _ in range(100):
                try:
                    self.require_active()
                    break
                except (ValueError, OSError):
                    time.sleep(0.1)
            else:
                raise ValueError("host did not activate this service bootstrap")
        except BaseException:
            self.close()
            raise

    def require_active(self, order=None):
        from dsnnml.service.ordinary_process_authority import applies
        if self.lock.stream.closed or capture_pod_process(1) != self.bootstrap["owner"]:
            raise ValueError("maintainer task-store ownership unavailable")
        if read(self.jobs / MARKER) != self.marker:
            raise ValueError("maintainer task-store marker changed")
        if order is not None and not applies(order):
            raise ValueError("first-version managed store supports ordinary supervised training only")
        payload = self._request()
        launch = payload["launch"]
        if (launch["bootstrap"] != self.bootstrap or launch["store_id"] != self.marker["store_id"]
                or self.launch is not None and self.launch != launch):
            raise ValueError("maintainer launch identity changed")
        self.launch = launch
        return launch

    def _request(self, source=None):
        try:
            payload = request(self.public, self.pin, "attest", launch=self.bootstrap, source=source)
        except InvalidSignature as exc:
            raise ValueError("maintainer signature invalid") from exc
        if "error" in payload or payload.get("state") != "active":
            raise ValueError("maintainer refused live attestation: " + payload.get("error", "inactive"))
        return payload

    def stop_observer(self, record):
        self.require_active(record["order"])
        old = record["run"].get(FIELD)
        if old == self.launch:
            return None  # Same instance still uses native per-process observations.
        if (not isinstance(old, dict) or old.get("store_id") != self.launch["store_id"]
                or old.get("target") != self.launch["target"]
                or type(old.get("generation")) is not int or old["generation"] >= self.launch["generation"]):
            raise ValueError("source was not enrolled in this host/store/container")
        payload = self._request(record["run"]["job_id"])
        if (payload.get("launch") != self.launch or payload.get("recovery_authorized") is not True
                or payload.get("receipt") != dict(launch=old, binding=proof_binding(record))):
            raise ValueError("source stopped receipt missing or immutable evidence changed")
        authority = record["run"]["ordinary_launch_authority"]
        if authority["owner"] != old["bootstrap"]["owner"]:
            raise ValueError("source Run owner is not its enrolled PID 1")
        captures = [authority["owner"]] + [entry.get("process") for entry in authority["processes"].values()]

        def stopped(capture):
            if (capture not in captures or type(capture) is not dict or set(capture) != {"identity", "sha256"}
                    or capture["identity"].get("scope") != authority["owner"]["identity"]["scope"]):
                raise ValueError("process not recorded in the stopped container scope")
            observed = observe_pod_process(capture["identity"], expected_sha256=capture["sha256"])
            if observed["status"] == "unknown" and observed["reason"] != "local_scope_changed":
                raise ValueError("stored process identity invalid")
            return "stopped"
        return stopped

    def close(self):
        self.lock.close()


def require_session(jobs, session):
    marker = Path(jobs) / MARKER
    if session is None:
        if marker.exists() or marker.is_symlink():
            raise ValueError("managed task store requires the maintainer service entry point")
        return
    if type(session) is not MaintainerSession or session.jobs != Path(jobs).absolute():
        raise ValueError("maintainer session/store mismatch")
    session.require_active()
