"""Bounded canonical FieldSurrogate data; no public admission or fitting."""

import math
import zipfile
from pathlib import Path

import numpy as np

from dsnnml.training.field_candidate_identity import MAX_FIELD_BYTES, field_candidate_fingerprint

_MEMBERS = {name + ".npy" for name in ("conditions", "coarse_fields", "dense_fields", "coarse_coords", "dense_coords")}


def load_field_candidate_data(path, *, sequence_length, stride, condition_variables, field_variables,
                              check=lambda: None):
    """Read one bounded NPZ into immutable canonical float32 arrays and identity.

    Validate every NPY header before any array allocation. The caller remains
    responsible for pinning file checksum/version, ownership and parent axes.
    This function accepts float32/64 physical arrays, never integer/object data.
    """
    path = Path(path)
    if not path.is_file() or path.suffix.lower() != ".npz" or path.stat().st_size > MAX_FIELD_BYTES:
        raise ValueError("field candidate requires a bounded local NPZ")
    with zipfile.ZipFile(path) as archive:
        if len(archive.namelist()) != len(_MEMBERS) or set(archive.namelist()) != _MEMBERS:
            raise ValueError("field candidate NPZ requires five exact members without duplicates")
        if sum(member.file_size for member in archive.infolist()) > MAX_FIELD_BYTES:
            raise ValueError("field candidate NPZ uncompressed budget exceeded")
        for name in sorted(_MEMBERS):
            check()
            member = archive.getinfo(name)
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("field candidate supports NPY 1.0 and 2.0 only")
                if dtype.kind != "f" or dtype.itemsize not in (4, 8):
                    raise ValueError("field candidate requires float32/64 arrays")
                if len(shape) != 2 or any(type(size) is not int or size <= 0 for size in shape):
                    raise ValueError("field candidate arrays require two nonempty axes")
                expected = stream.tell() + math.prod(shape) * dtype.itemsize
                if expected > MAX_FIELD_BYTES or expected != member.file_size:
                    raise ValueError("field candidate NPY allocation differs from member size or budget")
        arrays = {}
        for name in sorted(_MEMBERS):
            check()
            with archive.open(name) as stream:
                value = np.lib.format.read_array(stream, allow_pickle=False)
            for start in range(0, len(value), 256):
                check()
                block = value[start:start + 256]
                if not np.isfinite(block).all() or np.any(np.abs(block) > np.finfo(np.float32).max):
                    raise ValueError("field candidate values must be finite and representable in float32")
            canonical = np.ascontiguousarray(value, dtype=np.float32)
            canonical.setflags(write=False)
            arrays[name[:-4]] = canonical
    identity = field_candidate_fingerprint(arrays, sequence_length=sequence_length, stride=stride,
                                           condition_variables=condition_variables, field_variables=field_variables,
                                           check=check)
    return arrays, identity
