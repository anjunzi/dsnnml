"""Dual-source transition tasks with shared transactional analysis lifecycle."""

from dsnnml.service.analysis_report_store import AnalysisReportStore
from dsnnml.service.analysis_task_manager import AnalysisTaskManager
from dsnnml.service.benchmark_execution import read_benchmark_source
from dsnnml.service.transition_data import evaluate_transition_parquet


class TransitionDatasetTaskManager(AnalysisTaskManager):
    def __init__(self, source_manager, root):
        super().__init__(source_manager, root, AnalysisReportStore(
            source_manager.jobs_dir / "transition_dataset_reports", contract="service-parquet-transition-v1",
            access_guard=getattr(source_manager, "validate_storage_read", None)))

    def validate(self, body):
        from dsnnml.service.transition_dataset_api import TransitionDatasetRequest

        TransitionDatasetRequest.model_validate(body)

    def check_source(self, job_id, body):
        if job_id != body["high"]["job_id"]:
            raise ValueError("transition primary source mismatch")
        for side in ("high", "low"):
            ref = body[side]
            read_benchmark_source(self.sources, ref["job_id"], ref["model_sha256"])

    def evaluate(self, request, check):
        body = {key: value for key, value in request.items() if key != "source_job_id"}
        return evaluate_transition_parquet(self.sources, **body, check_cancelled=check)
