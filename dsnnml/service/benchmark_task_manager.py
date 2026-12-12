"""Benchmark dispatcher adapter; uses unchanged synchronous evidence contract."""

from dsnnml.service.analysis_report_store import AnalysisReportStore
from dsnnml.service.analysis_task_manager import AnalysisTaskManager
from dsnnml.service.benchmark_data import evaluate_benchmark_parquet
from dsnnml.service.benchmark_execution import read_benchmark_source


class BenchmarkTaskManager(AnalysisTaskManager):
    def __init__(self, source_manager, root):
        super().__init__(source_manager, root, AnalysisReportStore(
            source_manager.jobs_dir / "benchmark_source_reports", contract="service-parquet-benchmark-v1",
            access_guard=getattr(source_manager, "validate_storage_read", None)))

    def validate(self, body):
        from dsnnml.service.benchmark_source_api import BenchmarkSourceRequest

        BenchmarkSourceRequest.model_validate(body)

    def check_source(self, job_id, body):
        read_benchmark_source(self.sources, job_id, body["model_sha256"])

    def evaluate(self, request, check):
        body = {key: value for key, value in request.items() if key != "source_job_id"}
        return evaluate_benchmark_parquet(self.sources, request["source_job_id"], **body, check_cancelled=check)
