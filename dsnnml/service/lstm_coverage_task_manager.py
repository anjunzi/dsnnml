"""LSTM coverage tasks; same bounded inputs as synchronous evaluation."""

from dsnnml.service.analysis_report_store import AnalysisReportStore
from dsnnml.service.analysis_task_manager import AnalysisTaskManager
from dsnnml.service.lstm_coverage_source import (
    evaluate_lstm_run_coverage,
    read_lstm_coverage_source,
)


class LSTMCoverageTaskManager(AnalysisTaskManager):
    def __init__(self, source_manager, root):
        super().__init__(source_manager, root, AnalysisReportStore(
            source_manager.jobs_dir / "coverage_lstm_reports", contract="service-lstm-run-coverage-v1",
            access_guard=getattr(source_manager, "validate_storage_read", None)))

    def validate(self, body):
        from dsnnml.service.lstm_coverage_api import LSTMRunCoverageRequest

        LSTMRunCoverageRequest.model_validate(body)

    def check_source(self, job_id, body):
        _, _, _, evidence = read_lstm_coverage_source(self.sources._orders, self.sources.jobs_dir, job_id,
            read_guard=getattr(self.sources, "validate_storage_read", None))
        if evidence["dataset_sha256"] != body["dataset_sha256"]:
            raise ValueError("requested dataset differs from LSTM source")

    def evaluate(self, request, check):
        body = {key: value for key, value in request.items() if key != "source_job_id"}
        return evaluate_lstm_run_coverage(self.sources._orders, self.sources.jobs_dir,
            request["source_job_id"], **body, check_cancelled=check,
            read_guard=getattr(self.sources, "validate_storage_read", None))
