"""Read-only validation of materialized dataset artifacts.

The external platform owns dataset records, credentials and object storage.  This
module starts at the trust boundary after that platform has materialized one
immutable file locally.  It never downloads, uploads or writes dataset state.
"""

from __future__ import annotations

import hashlib
import math
import typing as _typing
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from dsnnml import __version__
from dsnnml._paths import io_path, plain_path
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.pod_dataset_validation import POD_DATASET_CONTRACTS

REPORT_SCHEMA_VERSION = "1.0"
VALIDATOR_VERSION = f"dsnnml-{__version__}"


class DatasetValidationParameterError(ValueError):
    """The artifact is readable, but training-fit parameters are invalid."""


CONTRACT_IDS = (
    "timeseries-supervised-v1",
    "field-snapshots-v1",
    "annulus-field-pairs-v1",
    "temporal-field-surrogate-v1",
    "continuous-lti-v1",
    "rbf-interpolation-v1",
    "window-anomaly-v1",
    "window-anomaly-search-v1",
    "grid-supervised-v1",
    "same-grid-temporal-v1",
    "offline-control-v1",
    "cnn-grid-sequence-v1",
    "modal-supervision-npz-v1",
    "cifar100-train-subset-v1",
) + POD_DATASET_CONTRACTS


@dataclass(frozen=True)
class ValidationFinding:
    code: str
    message: str
    category: str = "data_quality"
    field: str = ""
    severity: str = "issue"

    def to_dict(self) -> _typing.Dict[str, str]:
        return {
            "code": self.code,
            "message": self.message,
            "category": self.category,
            "field": self.field,
            "severity": self.severity,
        }


@dataclass
class DatasetValidationReport:
    contract_id: str
    artifact_id: str
    schema_version: str = REPORT_SCHEMA_VERSION
    validator_version: str = VALIDATOR_VERSION
    validated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    artifact_checksum: str = ""
    valid: bool = True
    findings: _typing.List[ValidationFinding] = field(default_factory=list)
    observed: _typing.Dict[str, Any] = field(default_factory=dict)

    def issue(
        self,
        code: str,
        message: str,
        *,
        category: str = "data_quality",
        field_name: str = "",
    ) -> None:
        self.findings.append(ValidationFinding(code, message, category, field_name, "issue"))
        self.valid = False

    def warning(
        self,
        code: str,
        message: str,
        *,
        category: str = "training_fit",
        field_name: str = "",
    ) -> None:
        self.findings.append(ValidationFinding(code, message, category, field_name, "warning"))

    def to_dict(self) -> _typing.Dict[str, Any]:
        issue_count = sum(item.severity == "issue" for item in self.findings)
        warning_count = sum(item.severity == "warning" for item in self.findings)
        return {
            "schema_version": self.schema_version,
            "validator_version": self.validator_version,
            "validated_at": self.validated_at,
            "contract_id": self.contract_id,
            "artifact_id": self.artifact_id,
            "artifact_checksum": self.artifact_checksum,
            "valid": self.valid,
            "findings": [item.to_dict() for item in self.findings],
            "observed": self.observed,
            "summary": {
                "issue_count": issue_count,
                "warning_count": warning_count,
                "data_quality_count": sum(
                    item.category == "data_quality" for item in self.findings
                ),
                "training_fit_count": sum(
                    item.category == "training_fit" for item in self.findings
                ),
            },
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with io_path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _string_list(parameters: _typing.Dict[str, Any], name: str) -> _typing.List[str]:
    if name not in parameters:
        return []
    value = parameters[name]
    if not isinstance(value, list) or not value or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise DatasetValidationParameterError(f"{name} must be a non-empty list of strings")
    normalized = [item.strip() for item in value]
    if len(normalized) != len(set(normalized)):
        raise DatasetValidationParameterError(f"{name} must not contain duplicates")
    return normalized


def _optional_positive_int(parameters: _typing.Dict[str, Any], name: str) -> _typing.Union[int, None]:
    if name not in parameters:
        return None
    value = parameters[name]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise DatasetValidationParameterError(f"{name} must be a positive integer")
    return value


def _temporal_ratios(parameters: _typing.Dict[str, Any]) -> _typing.Tuple[float, float, float]:
    ratios = []
    for name, default in (("train_ratio", 0.7), ("val_ratio", 0.15), ("test_ratio", 0.15)):
        value = parameters.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DatasetValidationParameterError(f"{name} must be a finite number")
        try:
            value = float(value)
        except (ValueError, OverflowError) as exc:
            raise DatasetValidationParameterError(f"{name} must be a finite number") from exc
        if not math.isfinite(value) or not 0.0 < value < 1.0:
            raise DatasetValidationParameterError(f"{name} must be between 0 and 1")
        ratios.append(value)
    # Match graph-native LSTM configuration validation and the Parquet loader.
    if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise DatasetValidationParameterError("train_ratio + val_ratio + test_ratio must sum to 1")
    return tuple(ratios)


def _check_float32_range(
    report: DatasetValidationReport, name: str, values: Any
) -> bool:
    """Check already-finite real data before a production float32 conversion."""
    import numpy as np

    limit = np.finfo(np.float32).max
    # Compare extrema without allocating another full-size narrowed array. Do
    # not use abs(): it can overflow for the minimum signed integer value.
    if values.size and (values.min() < -limit or values.max() > limit):
        report.issue(
            "DATASET_VALUE_OUT_OF_RANGE",
            f"{name} exceeds the finite float32 range required by production",
            field_name=name,
        )
        return False
    return True


def _numeric_finite(
    report: DatasetValidationReport,
    arrays: _typing.Dict[str, Any],
    *,
    require_float32: bool = False,
) -> bool:
    import numpy as np

    ok = True
    for name, value in arrays.items():
        if value.size == 0:
            report.issue(
                "DATASET_ARRAY_EMPTY",
                f"array {name} must not contain an empty axis",
                field_name=name,
            )
            ok = False
        elif not np.issubdtype(value.dtype, np.number) or np.iscomplexobj(value):
            report.issue(
                "DATASET_ARRAY_NOT_REAL_NUMERIC",
                f"array {name} must be real-valued numeric data",
                field_name=name,
            )
            ok = False
        elif not np.isfinite(value).all():
            report.issue(
                "DATASET_NON_FINITE_VALUE",
                f"array {name} contains NaN or infinite values",
                field_name=name,
            )
            ok = False
        elif require_float32 and not _check_float32_range(report, name, value):
            ok = False
    return ok


def _load_npz(
    path: Path,
    required: _typing.Set[str],
    report: DatasetValidationReport,
    *,
    require_float32: bool = False,
) -> _typing.Dict[str, Any]:
    import numpy as np

    with io_path(path).open("rb") as stream, np.load(stream, allow_pickle=False) as payload:
        missing = sorted(required - set(payload.files))
        if missing:
            report.issue(
                "DATASET_MEMBER_MISSING",
                "NPZ is missing arrays: " + ", ".join(missing),
                field_name="artifact",
            )
            return {}
        arrays = {name: np.asarray(payload[name]) for name in required}
    report.observed["members"] = {
        name: {"shape": list(value.shape), "dtype": str(value.dtype)}
        for name, value in sorted(arrays.items())
    }
    _numeric_finite(report, arrays, require_float32=require_float32)
    return arrays


def _validate_timeseries(
    path: Path,
    parameters: _typing.Dict[str, Any],
    report: DatasetValidationReport,
) -> None:
    import numpy as np
    import pandas as pd

    frame = pd.read_parquet(io_path(path))
    mapping = parameters.get("variable_mapping", {})
    if not isinstance(mapping, dict) or not all(
        isinstance(source, str) and isinstance(target, str)
        for source, target in mapping.items()
    ):
        raise DatasetValidationParameterError("variable_mapping must be an object of string values")
    frame = frame.rename(columns=mapping)
    if frame.empty:
        report.issue("DATASET_EMPTY", "Parquet must contain at least one row")
    inputs = _string_list(parameters, "input_variables")
    outputs = _string_list(parameters, "output_variables")
    selected = inputs + outputs
    if not selected:
        selected = [str(name) for name in frame.columns]
        report.warning(
            "TRAINING_BINDING_NOT_PROVIDED",
            "input_variables/output_variables were not provided; all columns were checked",
        )
    missing = [name for name in selected if name not in frame.columns]
    if missing:
        report.issue(
            "DATASET_COLUMN_MISSING",
            "Parquet is missing columns: " + ", ".join(missing),
            category="training_fit",
            field_name="parameters.input_variables",
        )
        return
    for name in selected:
        column = frame[name]
        if not pd.api.types.is_numeric_dtype(column):
            report.issue(
                "DATASET_COLUMN_NOT_NUMERIC",
                f"column {name} must be numeric",
                field_name=name,
            )
            continue
        values = column.to_numpy(dtype="float64", copy=False)
        if not np.isfinite(values).all():
            report.issue(
                "DATASET_NON_FINITE_VALUE",
                f"column {name} contains NaN or infinite values",
                field_name=name,
            )
        elif not _check_float32_range(report, name, values):
            continue
        elif len(values) > 1 and float(np.std(values)) == 0.0:
            report.warning(
                "DATASET_ZERO_VARIANCE",
                f"column {name} has zero variance",
                category="data_quality",
                field_name=name,
            )
    seq_len = _optional_positive_int(parameters, "seq_len")
    _optional_positive_int(parameters, "stride")
    train_ratio, val_ratio, _ = _temporal_ratios(parameters)
    if seq_len is not None:
        _check_temporal_split(report, len(frame), seq_len, train_ratio, val_ratio)
    else:
        report.warning(
            "TRAINING_WINDOW_NOT_PROVIDED",
            "seq_len was not provided; window compatibility was not checked",
            field_name="parameters.seq_len",
        )
    report.observed.update({"rows": int(len(frame)), "columns": [str(c) for c in frame.columns]})


def _validate_snapshots(
    path: Path,
    parameters: _typing.Dict[str, Any],
    report: DatasetValidationReport,
) -> None:
    import numpy as np
    import pandas as pd

    frame = pd.read_parquet(io_path(path))
    time_column = parameters.get("time_column")
    if time_column is not None and (
        not isinstance(time_column, str) or time_column not in frame.columns
    ):
        report.issue(
            "DATASET_TIME_COLUMN_MISSING",
            f"time_column does not exist: {time_column}",
            category="training_fit",
            field_name="parameters.time_column",
        )
        return
    columns = (
        _string_list(parameters, "columns")
        if parameters.get("columns") is not None
        else []
    )
    if not columns:
        columns = [
            str(column)
            for column in frame.select_dtypes(include="number").columns
            if column != time_column
        ]
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        report.issue(
            "DATASET_COLUMN_MISSING",
            "Parquet is missing columns: " + ", ".join(missing),
            field_name="parameters.columns",
        )
        return
    if not columns:
        report.issue(
            "DATASET_COLUMN_MISSING",
            "at least one numeric field column is required",
            field_name="parameters.columns",
        )
        return
    for name in columns:
        if not pd.api.types.is_numeric_dtype(frame[name]):
            report.issue(
                "DATASET_COLUMN_NOT_NUMERIC", f"column {name} must be numeric", field_name=name
            )
        elif not np.isfinite(frame[name].to_numpy(dtype="float64", copy=False)).all():
            report.issue(
                "DATASET_NON_FINITE_VALUE",
                f"column {name} contains NaN or infinite values",
                field_name=name,
            )
        else:
            _check_float32_range(report, name, frame[name].to_numpy(dtype="float64", copy=False))
    component = str(parameters.get("component") or "PODReducer")
    if component not in {"PODReducer", "DMDReducer"}:
        raise DatasetValidationParameterError("component must be PODReducer or DMDReducer")
    minimum = 4 if component == "DMDReducer" else 3
    if len(frame) < minimum:
        report.issue(
            "TRAINING_SAMPLE_COUNT_TOO_SMALL",
            f"{component} requires at least {minimum} snapshots",
            category="training_fit",
        )
    report.observed.update(
        {"rows": int(len(frame)), "field_columns": columns, "component": component}
    )


def _validate_annulus(
    path: Path,
    parameters: _typing.Dict[str, Any],
    report: DatasetValidationReport,
) -> None:
    arrays = _load_npz(path, {"conditions", "fields"}, report, require_float32=True)
    if not arrays:
        return
    conditions, fields = arrays["conditions"], arrays["fields"]
    if conditions.ndim != 2 or fields.ndim != 2:
        report.issue("DATASET_SHAPE_INVALID", "conditions and fields must both be two-dimensional")
        return
    if conditions.shape[0] != fields.shape[0]:
        report.issue(
            "DATASET_ROW_ALIGNMENT_INVALID", "conditions and fields must have the same row count"
        )
    if conditions.shape[0] < 4 or conditions.shape[1] < 1:
        report.issue(
            "TRAINING_SAMPLE_COUNT_TOO_SMALL",
            "at least four samples and one condition column are required",
            category="training_fit",
        )
    dimensions = [
        _optional_positive_int(parameters, name)
        for name in ("n_rings", "n_sectors", "n_vars")
    ]
    if all(value is not None for value in dimensions):
        expected = dimensions[0] * dimensions[1] * dimensions[2]
        if fields.shape[1] != expected:
            report.issue(
                "TRAINING_FIELD_WIDTH_MISMATCH",
                f"fields width must equal n_rings*n_sectors*n_vars={expected}",
                category="training_fit",
                field_name="fields",
            )
    else:
        report.warning(
            "TRAINING_GEOMETRY_NOT_PROVIDED",
            "n_rings/n_sectors/n_vars were not all provided; field width compatibility was not checked",
        )
    report.observed.update(
        {
            "samples": int(conditions.shape[0]),
            "condition_columns": int(conditions.shape[1]),
            "field_columns": int(fields.shape[1]),
        }
    )


def _validate_temporal_field(
    path: Path, parameters: _typing.Dict[str, Any], report: DatasetValidationReport
) -> None:
    required = {"conditions", "coarse_fields", "dense_fields", "coarse_coords", "dense_coords"}
    from dsnnml.training.field_candidate_data import validate_field_archive

    validate_field_archive(io_path(path))
    arrays = _load_npz(path, required, report, require_float32=True)
    if not arrays:
        return
    if any(value.ndim != 2 for value in arrays.values()):
        report.issue("DATASET_SHAPE_INVALID", "all arrays must be two-dimensional")
        return
    conditions = arrays["conditions"]
    coarse_fields, dense_fields = arrays["coarse_fields"], arrays["dense_fields"]
    coarse_coords, dense_coords = arrays["coarse_coords"], arrays["dense_coords"]
    if len({conditions.shape[0], coarse_fields.shape[0], dense_fields.shape[0]}) != 1:
        report.issue(
            "DATASET_ROW_ALIGNMENT_INVALID",
            "conditions, coarse_fields and dense_fields must share sample count",
        )
    if conditions.shape[0] < 12 or conditions.shape[1] < 1:
        report.issue(
            "TRAINING_SAMPLE_COUNT_TOO_SMALL",
            "at least 12 samples and one condition column are required",
            category="training_fit",
        )
    if (
        coarse_coords.shape[0] < 2
        or dense_coords.shape[0] < 2
        or coarse_coords.shape[1] not in {2, 3}
        or dense_coords.shape[1] != coarse_coords.shape[1]
    ):
        report.issue(
            "DATASET_COORDINATE_SHAPE_INVALID",
            "coarse/dense coordinates require at least two matching 2D or 3D points",
        )
        return
    if coarse_fields.shape[1] % coarse_coords.shape[0]:
        report.issue(
            "DATASET_FIELD_WIDTH_INVALID",
            "coarse_fields width must be divisible by coarse node count",
        )
        return
    n_vars = coarse_fields.shape[1] // coarse_coords.shape[0]
    if n_vars < 1 or dense_fields.shape[1] != dense_coords.shape[0] * n_vars:
        report.issue(
            "DATASET_FIELD_WIDTH_INVALID",
            "dense_fields width must equal dense node count times field variables",
        )
    report.observed.update(
        {
            "samples": int(conditions.shape[0]),
            "coarse_nodes": int(coarse_coords.shape[0]),
            "dense_nodes": int(dense_coords.shape[0]),
            "coordinate_dimensions": int(coarse_coords.shape[1]),
            "field_variables": int(n_vars),
        }
    )
    seq_len = _optional_positive_int(parameters, "seq_len")
    _optional_positive_int(parameters, "stride")
    if seq_len is not None:
        # FieldSurrogate uses a fixed 70/15/remainder split in production.
        _check_temporal_split(report, int(conditions.shape[0]), seq_len, 0.7, 0.15)
        from dsnnml.training.field_candidate_identity import MAX_FIELD_WINDOWS

        stride = _optional_positive_int(parameters, "stride") or 1
        if any((rows - seq_len) // stride + 1 > MAX_FIELD_WINDOWS for rows in report.observed["temporal_split_rows"].values()):
            report.issue("TRAINING_WINDOW_BUDGET_EXCEEDED", "each temporal split permits at most 100000 windows",
                         category="training_fit", field_name="parameters.stride")
    else:
        report.warning(
            "TRAINING_WINDOW_NOT_PROVIDED",
            "seq_len was not provided; window compatibility was not checked",
            field_name="parameters.seq_len",
        )


def _check_temporal_split(
    report: DatasetValidationReport,
    rows: int,
    seq_len: int,
    train_ratio: float,
    val_ratio: float,
) -> None:
    segment_rows = [int(rows * train_ratio), int(rows * val_ratio)]
    segment_rows.append(rows - sum(segment_rows))
    report.observed["temporal_split_rows"] = dict(
        zip(("train", "validation", "holdout"), segment_rows)
    )
    for name, count in report.observed["temporal_split_rows"].items():
        if count < seq_len:
            report.issue(
                "TRAINING_SPLIT_TOO_SHORT",
                f"{name} split has {count} rows, below seq_len={seq_len}",
                category="training_fit",
                field_name="parameters.seq_len",
            )


def _validate_lti(path: Path, parameters: _typing.Dict[str, Any], report: DatasetValidationReport) -> None:
    import numpy as np

    arrays = _load_npz(path, {"A", "B", "C", "D"}, report)
    if not arrays:
        return
    if any(value.ndim != 2 for value in arrays.values()):
        report.issue("DATASET_SHAPE_INVALID", "A/B/C/D must all be two-dimensional")
        return
    A, B, C, D = (arrays[name] for name in ("A", "B", "C", "D"))
    n = A.shape[0]
    if A.shape != (n, n) or n < 2:
        report.issue("DATASET_LTI_SHAPE_INVALID", "A must be square with at least two states")
        return
    if B.shape[0] != n or C.shape[1] != n or D.shape != (C.shape[0], B.shape[1]):
        report.issue("DATASET_LTI_SHAPE_INVALID", "B/C/D dimensions do not match A")
    if not np.allclose(D, 0.0, rtol=0.0, atol=1e-12):
        report.issue(
            "TRAINING_LTI_NOT_STRICTLY_PROPER",
            "D must be zero within absolute tolerance 1e-12",
            category="training_fit",
            field_name="D",
        )
    if _numeric_finite(report, {"A": A}) and not np.all(np.real(np.linalg.eigvals(A)) < -1e-9):
        report.issue(
            "TRAINING_LTI_UNSTABLE",
            "all eigenvalues of A must have real parts below -1e-9 for production stability",
            category="training_fit",
            field_name="A",
        )
    component = parameters.get("component")
    if component == "KrylovReducer" and B.shape[1] != 1:
        report.issue(
            "TRAINING_KRYLOV_MIMO_UNSUPPORTED",
            "KrylovReducer currently requires one input",
            category="training_fit",
            field_name="B",
        )
    report.observed.update(
        {"states": int(n), "inputs": int(B.shape[1]), "outputs": int(C.shape[0])}
    )
    order = _optional_positive_int(parameters, "order")
    if order is not None and order >= n:
        raise DatasetValidationParameterError(f"order must be in 1..{n - 1}")
    if order is None:
        report.warning(
            "TRAINING_ORDER_NOT_PROVIDED",
            "order was not provided; reduced-order compatibility was not checked",
            field_name="parameters.order",
        )


def _validate_rbf(path: Path, _parameters: _typing.Dict[str, Any], report: DatasetValidationReport) -> None:
    required = {
        "source_coords",
        "target_coords",
        "fit_samples",
        "validation_source_values",
        "validation_target_values",
    }
    arrays = _load_npz(path, required, report, require_float32=True)
    if not arrays:
        return
    source, target = arrays["source_coords"], arrays["target_coords"]
    fit = arrays["fit_samples"]
    validation_source = arrays["validation_source_values"]
    validation_target = arrays["validation_target_values"]
    if (
        source.ndim != 2
        or target.ndim != 2
        or source.shape[0] < 2
        or target.shape[0] < 1
        or source.shape[1] != target.shape[1]
        or source.shape[1] not in {1, 2, 3}
    ):
        report.issue(
            "DATASET_COORDINATE_SHAPE_INVALID",
            "source/target coordinates must contain matching 1D, 2D or 3D points",
        )
        return
    if fit.ndim not in {2, 3} or fit.shape[0] < 2 or fit.shape[1] != source.shape[0]:
        report.issue(
            "DATASET_RBF_FIT_SHAPE_INVALID",
            "fit_samples must have shape (M,S) or (M,S,V), with M>=2",
        )
    if (
        validation_source.ndim not in {2, 3}
        or validation_target.ndim != validation_source.ndim
        or validation_source.shape[0] < 1
        or validation_source.shape[0] != validation_target.shape[0]
        or validation_source.shape[1] != source.shape[0]
        or validation_target.shape[1] != target.shape[0]
        or (
            validation_source.ndim == 3 and validation_source.shape[2] != validation_target.shape[2]
        )
    ):
        report.issue(
            "DATASET_RBF_VALIDATION_SHAPE_INVALID",
            "validation source/target samples have incompatible shapes",
        )
    report.observed.update(
        {
            "source_points": int(source.shape[0]),
            "target_points": int(target.shape[0]),
            "coordinate_dimensions": int(source.shape[1]),
            "fit_samples": int(fit.shape[0]) if fit.ndim else 0,
            "validation_samples": (
                int(validation_source.shape[0]) if validation_source.ndim else 0
            ),
        }
    )


def _validate_anomaly(
    path: Path, parameters: _typing.Dict[str, Any], report: DatasetValidationReport, *, search=False
) -> None:
    from dsnnml.training.anomaly_data import (
        AnomalyDatasetError,
        open_anomaly_dataset,
        open_anomaly_search_dataset,
    )

    try:
        # Preflight uses system temporary storage, not a Job or external DB.
        # Required members are streamed just as in production execution.
        reader = open_anomaly_search_dataset if search else open_anomaly_dataset
        with reader(io_path(path), parameters) as data:
            anomalous = int(data.test_labels.sum())
            report.observed.update({
                "seq_len": data.seq_len,
                "n_sensors": data.n_sensors,
                "split_windows": {
                    "train": int(data.train_windows.shape[0]),
                    "calibration": int(data.calibration_windows.shape[0]),
                    "test": int(data.test_windows.shape[0]),
                },
                "test_label_counts": {
                    "normal": len(data.test_labels) - anomalous,
                    "anomalous": anomalous,
                },
                "members": {
                    name: {"shape": list(getattr(data, name).shape),
                           "runtime_dtype": str(getattr(data, name).dtype)}
                    for name in ("train_windows", "calibration_windows", "test_windows", "test_labels")
                },
            })
            if search:
                report.observed["split_windows"]["validation"] = int(data.validation_windows.shape[0])
                report.observed["members"]["validation_windows"] = {
                    "shape": list(data.validation_windows.shape), "runtime_dtype": str(data.validation_windows.dtype)}
    except AnomalyDatasetError as exc:
        report.issue(exc.code, str(exc), category=exc.category, field_name=exc.field)
        return
    report.warning(
        "DATASET_ANOMALY_SEMANTICS_UNVERIFIED",
        "Array structure cannot prove normality of train/validation/calibration windows, data provenance "
        "or disjoint source observations; the dataset owner must verify these requirements",
        category="data_quality",
        field_name="artifact",
    )
    if "seq_len" not in parameters:
        report.warning(
            "TRAINING_WINDOW_NOT_PROVIDED",
            "seq_len was not provided; model window length compatibility was not checked",
            field_name="parameters.seq_len",
        )
    if "sensor_variables" not in parameters:
        report.warning(
            "TRAINING_BINDING_NOT_PROVIDED",
            "sensor_variables was not provided; model sensor binding compatibility was not checked",
            field_name="parameters.sensor_variables",
        )


def _validate_anomaly_search(path, parameters, report):
    if "hpo" in parameters:
        from dsnnml.domain.anomaly_search import plan_anomaly_parameters
        try:
            candidates = plan_anomaly_parameters(parameters)
        except (ValueError, TypeError) as exc:
            raise DatasetValidationParameterError(str(exc)) from exc
        report.observed["search_plan"] = {"candidate_count": len(candidates),
            "reserved_epochs": sum(candidate["epochs"] for candidate in candidates),
            "objective": "final_epoch_validation_standardized_mse"}
    else:
        report.warning("SEARCH_PARAMETERS_NOT_PROVIDED", "hpo was not provided; search candidates were not checked",
                       field_name="parameters.hpo")
    _validate_anomaly(path, parameters, report, search=True)


def _validate_cnn(
    path: Path, parameters: _typing.Dict[str, Any], report: DatasetValidationReport
) -> None:
    from dsnnml.domain.cnn_geometry import AXIS_FIELDS, spatial_dimension
    from dsnnml.training.cnn_data import (
        MAX_UNCOMPRESSED_BYTES,
        CnnDatasetError,
        open_cnn_dataset,
    )

    try:
        with open_cnn_dataset(path, parameters) as data:
            report.observed.update({
                "in_channels": data.in_channels,
                "n_outputs": data.n_outputs,
                **dict(zip(AXIS_FIELDS[len(data.spatial_shape)], data.spatial_shape)),
                "split_samples": {
                    split: int(getattr(data, split + "_grids").shape[0])
                    for split in ("train", "validation", "test")
                },
                "members": {
                    name: {"shape": list(getattr(data, name).shape),
                           "runtime_dtype": str(getattr(data, name).dtype)}
                    for split in ("train", "validation", "test")
                    for name in (split + "_grids", split + "_targets")
                },
                "max_uncompressed_bytes": MAX_UNCOMPRESSED_BYTES,
            })
    except CnnDatasetError as exc:
        report.issue(exc.code, str(exc), category=exc.category, field_name=exc.field)
        return
    report.warning(
        "DATASET_GRID_SEMANTICS_UNVERIFIED",
        "Array structure cannot prove grid orientation, variable units, target semantics, "
        "data provenance or disjoint source observations; the dataset owner must verify them",
        category="data_quality", field_name="artifact",
    )
    for name in ("input_variables", "output_variables", *AXIS_FIELDS[spatial_dimension(parameters)]):
        if name not in parameters:
            report.warning(
                "TRAINING_BINDING_NOT_PROVIDED",
                f"{name} was not provided; model binding compatibility was not checked",
                field_name="parameters." + name,
            )


def _validate_same_grid_temporal(path, parameters, report):
    import zipfile

    from dsnnml.domain.temporal_graph import DATA_PARAMETERS
    from dsnnml.training.temporal_field_data import load_temporal_field

    if set(parameters) - DATA_PARAMETERS or not {"field_variables", "point_ids", "sequence_length"}.issubset(parameters):
        report.issue("DATASET_TEMPORAL_PARAMETERS_REQUIRED", "Provide graph.metadata.temporal_data only, including axes and sequence_length",
                     category="training_fit", field_name="parameters")
        return
    try:
        data = load_temporal_field(io_path(path), **parameters)
    except zipfile.BadZipFile as exc:
        report.issue("DATASET_ARTIFACT_UNREADABLE", str(exc), field_name="artifact")
        return
    report.observed.update({"snapshots_shape": list(data.snapshots.shape),
                            "time_step": float(data.times[1] - data.times[0]),
                            "split_windows": {name: len(plan) for name, plan in data.plans.items()}})
    report.warning("DATASET_TEMPORAL_SEMANTICS_UNVERIFIED", "The dataset owner must verify point identity, units and provenance",
                   category="data_quality", field_name="artifact")


def _validate_control_environment(path, parameters, report):
    from dsnnml.domain.sac_contract import sac_parameters
    from dsnnml.training.sac_offline import load_control_environment

    sac_parameters(parameters)
    data = load_control_environment(io_path(path))
    report.observed.update({"states": data["A"].shape[0], "actions": data["B"].shape[1],
                           "environment": "discrete_linear_simulation", "production_approved": False})


_VALIDATORS: _typing.Dict[str, Callable[[Path, _typing.Dict[str, Any], DatasetValidationReport], None]] = {
    "offline-control-v1": _validate_control_environment,
    "timeseries-supervised-v1": _validate_timeseries,
    "field-snapshots-v1": _validate_snapshots,
    "annulus-field-pairs-v1": _validate_annulus,
    "temporal-field-surrogate-v1": _validate_temporal_field,
    "continuous-lti-v1": _validate_lti,
    "rbf-interpolation-v1": _validate_rbf,
    "window-anomaly-v1": _validate_anomaly,
    "window-anomaly-search-v1": _validate_anomaly_search,
    "grid-supervised-v1": _validate_cnn,
    "same-grid-temporal-v1": _validate_same_grid_temporal,
}


def validate_dataset_artifact(
    contract_id: str,
    artifact_value: _typing.Dict[str, Any],
    parameters: _typing.Union[_typing.Dict[str, Any], None] = None,
    *, read_guard=None,
) -> DatasetValidationReport:
    """Validate one local immutable file and return all discoverable findings."""
    artifact_id = artifact_value.get("artifact_id", "")
    if not isinstance(artifact_id, str):
        artifact_id = ""
    report = DatasetValidationReport(contract_id=contract_id, artifact_id=artifact_id)
    try:
        from dsnnml.inference.storage_scope import require_independent_path

        # Only service construction can supply a live enrolled read guard.
        # Independent SDK callers retain conservative refusal by default.
        local = ArtifactRef.from_value(artifact_value).local_uri_path()
        if local is not None:
            (read_guard or require_independent_path)(local)
        if contract_id == "cifar100-train-subset-v1":
            from dsnnml.service.image_dataset import read_image_dataset

            if parameters:
                raise DatasetValidationParameterError("image subset integrity check does not accept training parameters")
            _, report.artifact_checksum, size = read_image_dataset(ArtifactRef.from_value(artifact_value))
            report.observed.update(format="npz", size_bytes=size, images=1000, image_shape=[3, 32, 32],
                                   layout="RGB_NCHW_uint8", fine_classes=100,
                                   partition_counts=dict(train=800, validation=100, smoke_holdout=100),
                                   source_provenance_verified=False, production_training_supported=False)
            return report
        if contract_id in POD_DATASET_CONTRACTS:
            from dsnnml.service.pod_dataset_validation import validate_pod_dataset

            validate_pod_dataset(contract_id, artifact_value, parameters, report)
            return report
        if contract_id == "modal-supervision-npz-v1":
            from dsnnml.domain.modal_parameters import validate_modal_parameters
            from dsnnml.service.modal_dataset import load_modal_dataset

            try:
                params = validate_modal_parameters(dict(parameters or {}))
            except (ValueError, TypeError) as exc:
                raise DatasetValidationParameterError(str(exc)) from exc
            pod, _, rows, evidence = load_modal_dataset(artifact_value, n_low=params["n_low"])
            report.artifact_checksum = evidence["checksum"]
            report.observed.update({
                "numeric_identity": evidence["numeric_identity"],
                "basis_shape": list(pod.basis.shape),
                "size_bytes": evidence["size_bytes"],
                "partition_sizes": {name: len(values) for name, values in rows.items()},
                "pod_fit_partition_verified": False,
                "physical_stability_verified": False,
            })
            report.warning("MODAL_SOURCE_NOT_CERTIFIED",
                           "行分区互斥不证明POD拟合无泄漏，数据有效不保证补偿效果或物理稳定。",
                           field_name="artifact")
            return report
        definition = (parameters or {}).get("component_definition")
        if isinstance(definition, dict) and definition.get("base_component") in (
                "PODReducer", "DMDReducer", "KrylovReducer", "BalancedTruncationReducer", "RBFLifter"):
            from dsnnml.domain.algorithm_definition import resolve_algorithm_parameters

            component = definition["base_component"]
            expected = "field-snapshots-v1" if component in ("PODReducer", "DMDReducer") else (
                "rbf-interpolation-v1" if component == "RBFLifter" else "continuous-lti-v1")
            try:
                if contract_id != expected:
                    raise ValueError("derived definition does not match dataset contract")
                supplied = dict(parameters)
                if supplied.pop("component", component) != component:
                    raise ValueError("dataset component differs from fixed definition")
                parameters = resolve_algorithm_parameters(component, supplied)
                parameters["component"] = component
            except ValueError as exc:
                raise DatasetValidationParameterError(str(exc)) from exc
        if contract_id == "cnn-grid-sequence-v1":
            # Keep checksum and parsing on the same bounded bytes, exactly as
            # the execution/source preview path; no generic unbounded prehash.
            from dsnnml.domain.cnn_temporal import temporal_parameters
            from dsnnml.service.cnn_temporal_validation import validate_cnn_temporal_data

            try:
                params = temporal_parameters(dict(parameters or {}))
            except (ValueError, TypeError) as exc:
                raise DatasetValidationParameterError(str(exc)) from exc
            observed = validate_cnn_temporal_data(artifact_value, params)
            report.artifact_checksum = "sha256:" + observed["file_sha256"]
            report.observed.update(observed)
            for warning in observed["warnings_zh"]:
                report.warning("CNN_TEMPORAL_SOURCE_NOT_VALIDATED", warning, field_name="artifact")
            return report
        if contract_id not in _VALIDATORS:
            report.issue(
                "DATASET_CONTRACT_UNKNOWN",
                f"unknown dataset contract: {contract_id}",
                field_name="contract_id",
            )
            return report
        artifact = ArtifactRef.from_value(artifact_value)
        if contract_id in {"same-grid-temporal-v1", "offline-control-v1"} and not artifact.checksum:
            report.issue("DATASET_TEMPORAL_CHECKSUM_REQUIRED", "same-grid temporal production requires a checksum-pinned source",
                         category="training_fit", field_name="artifact.checksum")
        path = artifact.local_path()
        if path is None:
            report.issue(
                "DATASET_ARTIFACT_NOT_LOCAL",
                "artifact URI must be a local path or file URI",
                field_name="artifact.uri",
            )
            return report
        if not io_path(path).is_file():
            report.issue(
                "DATASET_ARTIFACT_NOT_FILE",
                "dataset artifact must be one local file",
                field_name="artifact.uri",
            )
            return report
        metadata_contract = artifact.metadata.get("contract_id")
        if metadata_contract is not None and metadata_contract != contract_id:
            report.issue(
                "DATASET_CONTRACT_MISMATCH",
                "artifact metadata contract_id does not match the requested contract",
                category="training_fit",
                field_name="artifact.metadata.contract_id",
            )
        expected_format = (
            "parquet"
            if contract_id in {"timeseries-supervised-v1", "field-snapshots-v1"}
            else "npz"
        )
        accepted = (
            {expected_format, "application/parquet"}
            if expected_format == "parquet"
            else {"npz", "application/x-npz"}
        )
        if contract_id == "annulus-field-pairs-v1":
            accepted.add("application/npz")
        if artifact.format and artifact.format.lower() not in accepted:
            report.issue(
                "DATASET_FORMAT_MISMATCH",
                f"artifact format must be {expected_format}",
                field_name="artifact.format",
            )
            return report
        valid_suffixes = {".parquet", ".pq"} if expected_format == "parquet" else {".npz"}
        if path.suffix.lower() not in valid_suffixes:
            report.issue(
                "DATASET_FILE_EXTENSION_MISMATCH",
                f"file extension must identify {expected_format}",
                field_name="artifact.uri",
            )
            return report
        report.observed.update(
            {
                "path": str(plain_path(io_path(path).resolve())),
                "size_bytes": io_path(path).stat().st_size,
                "format": expected_format,
            }
        )
        report.artifact_checksum = _sha256(path)
        _VALIDATORS[contract_id](path, dict(parameters or {}), report)
        if contract_id == "offline-control-v1" and "control_semantics" in artifact.metadata:
            from dsnnml.domain.sac_semantics import validate_control_semantics

            try:
                report.observed["control_semantics"] = validate_control_semantics(
                    artifact.metadata["control_semantics"], report.observed["states"], report.observed["actions"])
            except ValueError as exc:
                report.issue("DATASET_CONTROL_SEMANTICS_INVALID", str(exc), category="training_fit",
                             field_name="artifact.metadata.control_semantics")
    except DatasetValidationParameterError as exc:
        report.issue(
            "DATASET_VALIDATION_PARAMETER_INVALID",
            str(exc),
            category="training_fit",
            field_name="parameters",
        )
    except (FileNotFoundError, OSError, TypeError, ValueError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
        report.issue("DATASET_ARTIFACT_UNREADABLE", str(exc), field_name="artifact")
    finally:
        report.validated_at = datetime.now(timezone.utc).isoformat()
    return report
