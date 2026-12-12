"""One pinned physical-row Parquet benchmark case, not a holdout certificate."""

import copy

from dsnnml.service.benchmark_execution import evaluate_benchmark_source
from dsnnml.service.bounded_parquet import read_parquet_selection
from dsnnml.service.sensitivity_source import _digest


def evaluate_benchmark_parquet(manager, job_id, model_sha256, artifact, *, input_columns,
                                target_column, row_start, row_stop, case, check_cancelled=None):
    if (not isinstance(input_columns, list) or not 1 <= len(input_columns) <= 32
            or not isinstance(target_column, str) or target_column in input_columns):
        raise ValueError("requires distinct inputs and one target column")
    expected = {"name", "metrics", "pass_rule", "min_pass", "output_name", "output_unit",
                "output_index", "input_names", "input_units"}
    if not isinstance(case, dict) or set(case) != expected:
        raise ValueError("benchmark file case fields mismatch")
    if check_cancelled is not None:
        check_cancelled()
    with read_parquet_selection(artifact, input_columns + [target_column], row_start, row_stop,
                               max_columns=33, max_rows=2048,
                               read_guard=getattr(manager, "validate_storage_read", None)) as (values, evidence):
        body = copy.deepcopy(case)
        body.update(inputs=values[:, :-1].tolist(), targets=values[:, -1].tolist())
        numerical = evaluate_benchmark_source(manager, job_id, model_sha256, [body], check_cancelled=check_cancelled)
        result = {"contract": "service-parquet-benchmark-v1", "evaluation": numerical, "dataset": evidence,
                  "input_columns": list(input_columns), "target_column": target_column,
                  "dataset_binding_verified": True, "dataset_contract_verified": False,
                  "independent_holdout_verified": False, "persisted": False, "created_jobs": 0}
        result["report_sha256"] = _digest(result)
    if check_cancelled is not None:
        check_cancelled()
    return result
