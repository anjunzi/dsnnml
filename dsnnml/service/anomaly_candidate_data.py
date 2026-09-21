"""Pinned, bounded anomaly windows shared by candidate validation and evaluation."""

import hashlib
import zipfile
from contextlib import contextmanager

from dsnnml.domain.candidate_assessment import validate_assessment_artifact

MAX_DATA_BYTES = 256 * 1024 * 1024
MAX_TEST_WINDOWS = 100000


def _digest(path, check):
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        while True:
            check("anomaly_candidate_data_hash")
            block = stream.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > MAX_DATA_BYTES:
                raise ValueError("anomaly candidate file exceeds size budget")
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def open_anomaly_candidate_data(value, parameters, *, workspace=None, check=lambda point: None):
    """Yield (ArtifactRef, mapped validated dataset, actual array fingerprint).

    File and declared archive expansion are checked before native array loading.
    Canonical arrays and test-window count are checked after the existing bounded
    conversion. This is not a hard RSS/disk limit; timed preflight remains needed.
    """
    from dsnnml.service.anomaly_snapshot import anomaly_dataset_fingerprint
    from dsnnml.training.anomaly_data import open_anomaly_dataset

    if not isinstance(parameters, dict) or type(parameters.get("seq_len")) is not int or parameters["seq_len"] < 2:
        raise ValueError("anomaly candidate requires a valid seq_len")
    ref = validate_assessment_artifact(value, parameters, "TransformerAnomalyDetector")
    path = ref.local_path(verify_checksum=False)
    if (path is None or not path.is_file() or path.suffix.lower() != ".npz"
            or path.stat().st_size > MAX_DATA_BYTES):
        raise ValueError("anomaly candidate requires a bounded local NPZ")
    expected = ref.checksum[7:].lower()
    if _digest(path, check) != expected:
        raise ValueError("anomaly candidate dataset checksum mismatch")
    with zipfile.ZipFile(path) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > MAX_DATA_BYTES:
            raise ValueError("anomaly candidate expanded archive exceeds size budget")
    with open_anomaly_dataset(path, parameters, workspace=workspace,
                              cancellation_check=lambda: check("anomaly_candidate_data_read")) as data:
        names = ("train_windows", "calibration_windows", "test_windows", "test_labels")
        if sum(getattr(data, name).nbytes for name in names) > MAX_DATA_BYTES:
            raise ValueError("anomaly candidate canonical arrays exceed size budget")
        if len(data.test_windows) > MAX_TEST_WINDOWS:
            raise ValueError("anomaly candidate test window count exceeds evaluation budget")
        fingerprint = anomaly_dataset_fingerprint(data, check=lambda: check("anomaly_candidate_data_fingerprint"))
        if _digest(path, check) != expected:
            raise ValueError("anomaly candidate dataset changed during loading")
        yield ref, data, fingerprint
        if _digest(path, check) != expected:
            raise ValueError("anomaly candidate dataset changed during use")
