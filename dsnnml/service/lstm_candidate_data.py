"""Pinned single-trajectory data for LSTM candidate checks and paired evaluation."""

from __future__ import annotations

import hashlib
import math
from contextlib import contextmanager
from dataclasses import replace

from dsnnml.domain.artifacts import ArtifactRef

MAX_DATA_BYTES = 256 * 1024 * 1024
MAX_FOOTER_BYTES = 8 * 1024 * 1024


def _digest(path, check):
    size, digest = 0, hashlib.sha256()
    check("lstm_candidate_data_hash_open")
    with path.open("rb") as stream:
        while True:
            check("lstm_candidate_data_hash")
            block = stream.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > MAX_DATA_BYTES:
                raise ValueError("LSTM candidate file exceeds size budget")
            digest.update(block)
    check("lstm_candidate_data_hash_complete")
    return digest.hexdigest()


def _check_configuration(config):
    for name in ("seq_len", "stride", "batch_size"):
        value = getattr(config, name)
        if type(value) is not int or value < 1:
            raise ValueError("invalid LSTM window parameter: " + name)
    ratios = (config.train_ratio, config.val_ratio, config.test_ratio)
    if (any(type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1 for value in ratios)
            or not math.isclose(sum(ratios), 1, abs_tol=1e-8)):
        raise ValueError("invalid LSTM temporal split ratios")


@contextmanager
def open_lstm_candidate_data(value, config, *, check=lambda point: None, read_guard=None):
    """Yield (ArtifactRef, three loaders, window fingerprint) without fitting anything.

    Caps file/footer, declared Parquet expansion and materialized window sizes.
    These are admission guards, not a hard RSS limit; timed preview isolation is
    still required. No directory or remote data fallback is accepted here.
    """
    import pyarrow.parquet as pq

    from dsnnml.inference.storage_scope import require_independent_path
    from dsnnml.service.lstm_snapshot import window_dataset_fingerprint
    from dsnnml.training.parquet_data import make_parquet_loaders

    _check_configuration(config)
    ref = ArtifactRef.from_value(value)
    ref.validate()
    if (ref.kind != "dataset" or ref.format not in {"parquet", "application/parquet"}
            or not ref.checksum.startswith("sha256:")
            or ref.metadata.get("contract_id") != "timeseries-supervised-v1"):
        raise ValueError("LSTM candidate requires a pinned timeseries-supervised-v1 Parquet")
    version = ref.metadata.get("dataset_version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("LSTM candidate requires metadata.dataset_version")
    for axis in ("input_variables", "output_variables"):
        names = ref.metadata.get(axis)
        if (not isinstance(names, list) or not names
                or any(not isinstance(name, str) or not name.strip() or name != name.strip() for name in names)
                or len(names) != len(set(names)) or names != getattr(config, axis)):
            raise ValueError("LSTM candidate variable order mismatch: " + axis)
    path = ref.local_uri_path()
    guard = require_independent_path if read_guard is None else read_guard
    if path is not None:
        guard(path)
    if (path is None or not path.is_file() or path.suffix.lower() not in {".parquet", ".pq"}
            or path.stat().st_size > MAX_DATA_BYTES):
        raise ValueError("LSTM candidate requires a bounded local Parquet file")

    def checked(point):
        check(point)
        guard(path)

    expected = ref.checksum[7:].lower()
    if _digest(path, checked) != expected:
        raise ValueError("LSTM candidate dataset checksum mismatch")
    # Inspect footer length before handing metadata to the native decoder.
    with path.open("rb") as stream:
        if stream.read(4) != b"PAR1":
            raise ValueError("invalid LSTM Parquet header")
        stream.seek(-8, 2)
        tail = stream.read(8)
        footer_size = int.from_bytes(tail[:4], "little")
        if tail[4:] != b"PAR1" or not 0 < footer_size <= min(MAX_FOOTER_BYTES, path.stat().st_size - 12):
            raise ValueError("invalid or oversized LSTM Parquet footer")
    checked("lstm_candidate_data_metadata")
    metadata = pq.read_metadata(path)
    checked("lstm_candidate_data_metadata_loaded")
    expanded = sum(metadata.row_group(index).total_byte_size for index in range(metadata.num_row_groups))
    if expanded > MAX_DATA_BYTES:
        raise ValueError("LSTM candidate expanded Parquet exceeds size budget")
    rows = metadata.num_rows
    train, val = int(rows * config.train_ratio), int(rows * config.val_ratio)
    lengths = (train, val, rows - train - val)
    if min(lengths) < config.seq_len:
        raise ValueError("LSTM candidate requires at least one window per temporal split")
    windows = sum((length - config.seq_len) // config.stride + 1 for length in lengths)
    window_bytes = windows * config.seq_len * (len(config.input_variables) + len(config.output_variables)) * 4
    if window_bytes > MAX_DATA_BYTES:
        raise ValueError("LSTM candidate window expansion exceeds size budget")
    checked("lstm_candidate_data_read")
    loaders = make_parquet_loaders(replace(config, source_path=str(path)))
    checked("lstm_candidate_data_loaded")
    fingerprint = window_dataset_fingerprint(loaders, lambda: checked("lstm_candidate_data_fingerprint"))
    if _digest(path, checked) != expected:
        raise ValueError("LSTM candidate dataset changed during loading")
    yield ref, loaders, fingerprint
    if _digest(path, checked) != expected:
        raise ValueError("LSTM candidate dataset changed during use")
