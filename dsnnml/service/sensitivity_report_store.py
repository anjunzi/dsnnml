"""Sensitivity-specific contract for shared immutable analysis report storage."""

from dsnnml.service.analysis_report_store import AnalysisReportStore


class SensitivityReportStore(AnalysisReportStore):
    def __init__(self, root):
        super().__init__(root, contract="service-sensitivity-evaluation-v1")
