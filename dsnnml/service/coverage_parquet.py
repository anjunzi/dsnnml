"""Pinned physical-row coverage; not temporal windowing or Run admission."""

from dsnnml.analysis.coverage_report import coverage_report
from dsnnml.service.bounded_parquet import read_parquet_selection
from dsnnml.service.sensitivity_source import _digest


def evaluate_parquet_coverage(artifact, columns, row_start, row_stop, parameters, *, read_guard=None):
    with read_parquet_selection(artifact, columns, row_start, row_stop,
                                read_guard=read_guard) as (values, evidence):
        result = coverage_report(values.tolist(), **parameters)
        result["limitations_zh"][0] = "按Parquet物理行序及原列名选择并转float32；不排序、不映射、不造窗，不证明实际训练切分。"
        report = {"contract": "service-coverage-source-v1", "coverage": result, "source": evidence,
                  "dataset_contract_verified": False, "training_split_verified": False,
                  "persisted": False, "created_jobs": 0}
        report["report_sha256"] = _digest(report)
    return report
