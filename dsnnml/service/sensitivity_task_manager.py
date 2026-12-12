"""Sensitivity adapter for the common bounded analysis lifecycle."""

from dsnnml.service.analysis_task_manager import AnalysisTaskManager
from dsnnml.service.sensitivity_execution import evaluate_source
from dsnnml.service.sensitivity_report_store import SensitivityReportStore
from dsnnml.service.sensitivity_source import read_sensitivity_source


class SensitivityTaskManager(AnalysisTaskManager):
    def __init__(self, source_manager, root):
        super().__init__(source_manager, root,
                         SensitivityReportStore(source_manager.jobs_dir / "sensitivity_reports",
                            access_guard=getattr(source_manager, "validate_storage_read", None)))

    def validate(self, body):
        from dsnnml.analysis.sensitivity_report import plan_sensitivity

        plan_sensitivity(body["analysis"])

    def check_source(self, job_id, body):
        read_sensitivity_source(self.sources, job_id, body["model_sha256"])

    def evaluate(self, request, check):
        return evaluate_source(self.sources, request["source_job_id"], request["model_sha256"],
                               request["analysis"], request["selection"], check_cancelled=check)
