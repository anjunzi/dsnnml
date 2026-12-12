"""Bind transition inputs and times to one immutable physical Parquet slice."""

import copy

from dsnnml.service.bounded_parquet import read_parquet_selection
from dsnnml.service.sensitivity_source import _digest
from dsnnml.service.transition_source import evaluate_transition_sources


def evaluate_transition_parquet(manager, high, low, artifact, *, input_columns, time_column,
                                row_start, row_stop, window, check_cancelled=None):
    fixed = copy.deepcopy(dict(high=high, low=low, artifact=artifact, input_columns=input_columns,
                               time_column=time_column, row_start=row_start, row_stop=row_stop, window=window))
    columns = fixed["input_columns"]
    if (not isinstance(columns, list) or not 1 <= len(columns) <= 32
            or not isinstance(fixed["time_column"], str) or fixed["time_column"] in columns):
        raise ValueError("requires distinct input columns and a time column")
    for side in ("high", "low"):
        if not isinstance(fixed[side], dict) or len(fixed[side].get("input_names", [])) != len(columns):
            raise ValueError("physical input columns must match declared model input width")

    def check():
        if check_cancelled is not None:
            check_cancelled()

    check()
    # Time stays float64; the existing model adapter separately checks float32 inputs.
    with read_parquet_selection(fixed["artifact"], columns + [fixed["time_column"]],
                               fixed["row_start"], fixed["row_stop"], max_columns=33,
                               max_rows=2048, value_dtype="float64",
                               read_guard=getattr(manager, "validate_storage_read", None)) as (values, evidence):
        check()
        evaluation = evaluate_transition_sources(manager, fixed["high"], fixed["low"],
            values[:, :-1].tolist(), values[:, -1].tolist(), fixed["window"], check_cancelled=check)
        report = dict(contract="service-parquet-transition-v1", evaluation=evaluation, dataset=evidence,
            input_columns=columns, time_column=fixed["time_column"], selection_dtype="float64",
            input_request_sha256=_digest(fixed), dataset_binding_verified=True,
            dataset_contract_verified=False, physical_semantics_verified=False,
            training_performed=False, session_mutated=False, persisted=False, created_jobs=0)
        report["report_sha256"] = _digest(report)
    check()
    return report
