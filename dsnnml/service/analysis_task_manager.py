"""Single bounded analysis dispatcher, without training order mutations."""

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

from dsnnml.service.sensitivity_owner_lock import AnalysisOwnerLock
from dsnnml.service.sensitivity_task_repository import SensitivityTaskRepository


class AnalysisStopped(RuntimeError):
    pass


class AnalysisTaskManager:
    """Shared lifecycle; subclasses supply validation, source and evaluation."""

    def __init__(self, source_manager, root, reports):
        self.sources = source_manager
        access_guard = getattr(source_manager, "validate_storage_read", None)
        self._ownership = AnalysisOwnerLock(root / "dispatcher.lock", access_guard=access_guard)
        try:
            self.repository = SensitivityTaskRepository(root / "tasks.sqlite3", access_guard=access_guard)
            self.repository.interrupt_abandoned()
        except BaseException:
            self._ownership.close()
            raise
        self.reports = reports
        self.owner = uuid.uuid4().hex
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._futures = {}

    def submit(self, job_id, body, idempotency_key):
        # Public schema validation remains the caller's responsibility.
        self.validate(body)
        request = dict(body, source_job_id=job_id)
        with self._lock:
            if self._stopping.is_set():
                raise RuntimeError("analysis dispatcher is stopping")
            replayed = self.repository.replay(request, idempotency_key)
            if replayed is not None:
                return replayed, True
            self._futures = {key: future for key, future in self._futures.items() if not future.done()}
            if len(self._futures) >= 16:
                raise RuntimeError("analysis queue full")
            self.check_source(job_id, body)
            record, replay = self.repository.submit(request, idempotency_key)
            if not replay:
                self._futures[record["task_id"]] = self._pool.submit(self._run, record["task_id"])
            return record, replay

    def _run(self, task_id):
        if not self.repository.claim(task_id, self.owner):
            return
        def check():
            if self._stopping.is_set():
                raise AnalysisStopped("service stopping")
            if self.repository.get(task_id)["status"] == "canceling":
                raise AnalysisStopped("analysis canceled")
        try:
            check()
            request = self.repository.get(task_id)["request"]
            report = self.evaluate(request, check)
            check()
            self.repository.publish(task_id, self.owner, lambda: self.reports.put(report))
        except Exception as exc:
            code = "ANALYSIS_STOPPED" if isinstance(exc, AnalysisStopped) else "ANALYSIS_FAILED"
            # canceling is converted to canceled by the transactional repository.
            self.repository.finish(task_id, self.owner, error_code=code)

    def get(self, task_id):
        return self.repository.get(task_id)

    def validate(self, body):
        raise NotImplementedError

    def check_source(self, job_id, body):
        raise NotImplementedError

    def evaluate(self, request, check):
        raise NotImplementedError

    def cancel(self, task_id):
        return self.repository.cancel(task_id)

    def shutdown(self):
        with self._lock:
            self._stopping.set()
        self._pool.shutdown(wait=True)
        self._ownership.close()
