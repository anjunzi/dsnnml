"""Pinned physical-row numeric selection with a post-use byte recheck."""

import io
from contextlib import contextmanager

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dsnnml.service.pod_projection_execution import _read, _reference

MAX_BYTES = 8 * 1024 * 1024


@contextmanager
def read_parquet_selection(artifact, columns, row_start, row_stop, *, max_columns=16, max_rows=4096,
                           value_dtype="float32", read_guard=None):
    if value_dtype not in ("float32", "float64"):
        raise ValueError("selection dtype must be float32 or float64")
    ref = _reference(artifact, "dataset", "parquet")
    if ref.metadata != {"contract_id": "timeseries-supervised-v1"}:
        raise ValueError("requires timeseries-supervised-v1 metadata")
    if (not isinstance(columns, list) or not 1 <= len(columns) <= max_columns
            or any(not isinstance(c, str) or not c.strip() or len(c) > 128 for c in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError("select bounded unique physical column names")
    if (type(row_start) is not int or type(row_stop) is not int or not 0 <= row_start < row_stop
            or row_stop - row_start > max_rows):
        raise ValueError("select an explicit bounded physical row interval")
    from dsnnml.inference.storage_scope import require_independent_path

    guard = read_guard or require_independent_path
    local = ref.local_uri_path()
    if local is not None:
        guard(local)
    raw = _read(ref, MAX_BYTES)
    footer = int.from_bytes(raw[-8:-4], "little")
    if (len(raw) < 12 or raw[:4] != b"PAR1" or raw[-4:] != b"PAR1"
            or not 0 < footer <= min(128 * 1024, len(raw) - 12)):
        raise ValueError("invalid or oversized Parquet footer")
    reader = pq.ParquetFile(io.BytesIO(raw), thrift_string_size_limit=128 * 1024,
                            thrift_container_size_limit=4096)
    metadata, schema = reader.metadata, reader.schema_arrow
    if (not 1 <= metadata.num_rows <= 65536 or not 1 <= len(schema) <= 256
            or not 1 <= metadata.num_row_groups <= 256 or len(set(schema.names)) != len(schema)
            or sum(metadata.row_group(i).total_byte_size for i in range(metadata.num_row_groups)) > MAX_BYTES
            or row_stop > metadata.num_rows or metadata.num_rows * len(columns) > 500000):
        raise ValueError("Parquet shape, selection or declared expansion exceeds coverage budget")
    for name in columns:
        if name not in schema.names:
            raise ValueError("selected column missing")
        dtype = schema.field(name).type
        if not (pa.types.is_integer(dtype) or pa.types.is_floating(dtype)):
            raise ValueError("selected columns must be flat real numeric types")
    # Keep file row order and selected column order. No pandas index handling,
    # renaming, sorting, filling or cross-split temporal window construction.
    table = reader.read(columns=columns, use_threads=False)
    if table.num_rows != metadata.num_rows or any(table[name].null_count for name in columns):
        raise ValueError("selected columns contain nulls or inconsistent row counts")
    values = np.column_stack([table[name].to_numpy() for name in columns])
    with np.errstate(over="ignore", invalid="ignore"):
        values = values.astype(value_dtype)
    if not np.isfinite(values).all():
        raise ValueError("all selected columns must be finite " + value_dtype + ", including outside selected rows")
    evidence = {"artifact_id": ref.artifact_id, "version": ref.version, "checksum": ref.checksum,
                "contract_id": "timeseries-supervised-v1", "member": "physical_rows",
                "columns": list(columns), "row_start": row_start, "row_stop": row_stop,
                "source_shape": [metadata.num_rows, len(schema)], "size_bytes": len(raw)}
    yield values[row_start:row_stop], evidence
    if local is not None:
        guard(local)
    if _read(ref, MAX_BYTES) != raw:
        raise ValueError("Parquet changed during analysis")
    if local is not None:
        guard(local)
