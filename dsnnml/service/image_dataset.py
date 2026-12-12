"""Bounded reader for the local, fixed-size CIFAR-100 classification subset."""

import hashlib
import io
import math
import re
import zipfile

import numpy as np

from dsnnml._paths import io_path

CONTRACT = "cifar100-train-subset-v1"
MAX_BYTES = 4 * 1024 * 1024
MEMBERS = {
    "images": ((1000, 3, 32, 32), np.dtype("u1")),
    "labels": ((1000,), np.dtype("<i8")),
    "source_indices": ((1000,), np.dtype("<i4")),
    "split": ((1000,), np.dtype("u1")),
}


def read_image_dataset(artifact):
    """Load the exact bytes verified against the artifact, never a later reread."""
    # Hash only the bounded payload below; local_path's default checksum pass
    # would read the entire file before the input-size gate can reject it.
    path = artifact.local_path(verify_checksum=False)
    if (path is None or path.suffix.lower() != ".npz" or artifact.kind != "dataset"
            or artifact.format not in {"npz", "application/x-npz"}
            or not isinstance(artifact.version, str) or not artifact.version.strip()
            or artifact.metadata.get("contract_id") != CONTRACT
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.checksum or "")):
        raise ValueError("image subset requires a local dataset NPZ with contract, version and SHA-256")
    if not io_path(path).is_file():
        raise ValueError("image subset must be one regular file")
    with io_path(path).open("rb") as handle:
        payload = handle.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise ValueError("image subset exceeds 4 MiB compressed input budget")
    digest = "sha256:" + hashlib.sha256(payload).hexdigest()
    if digest != artifact.checksum:
        raise ValueError("image subset SHA-256 does not match the fixed reference")
    arrays = {}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        files = archive.namelist()
        if len(files) != len(MEMBERS) or set(files) != {name + ".npy" for name in MEMBERS}:
            raise ValueError("image subset requires exactly four unique NPY members")
        for name, (expected_shape, expected_dtype) in MEMBERS.items():
            member = archive.getinfo(name + ".npy")
            data_size = math.prod(expected_shape) * expected_dtype.itemsize
            if (not data_size < member.file_size <= data_size + 1024
                    or member.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                    or member.flag_bits & 1):
                raise ValueError("image subset member size or encoding is not permitted")
            raw = archive.read(member)
            buffer = io.BytesIO(raw)
            version = np.lib.format.read_magic(buffer)
            if version != (1, 0):
                raise ValueError("image subset members must use NPY 1.0")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(buffer)
            start = buffer.tell()
            if (shape != expected_shape or dtype != expected_dtype or fortran
                    or len(raw) - start != data_size):
                raise ValueError("image subset member shape, type or layout is invalid")
            arrays[name] = np.frombuffer(raw, dtype=dtype, offset=start).reshape(shape)
    labels, split, indices = (arrays[k] for k in ("labels", "split", "source_indices"))
    if (not np.all((labels >= 0) & (labels < 100)) or not np.all(split <= 2)
            or not np.all((indices >= 0) & (indices < 50000)) or len(np.unique(indices)) != 1000):
        raise ValueError("image labels, splits or unique official training row indices are invalid")
    for partition, expected in enumerate((8, 1, 1)):
        if not np.all(np.bincount(labels[split == partition], minlength=100) == expected):
            raise ValueError("each fine label requires exactly 8/1/1 images per partition")
    return arrays, digest, len(payload)
