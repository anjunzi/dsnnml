"""Generate a byte-reproducible synthetic modal NPZ; never train or overwrite."""

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np


def generate(path):
    path = Path(path)
    arrays = dict(basis=np.eye(3, dtype="<f8"), mean=np.zeros(3, dtype="<f8"),
                  snapshots=np.arange(18, dtype="<f8").reshape(6, 3),
                  train_rows=np.array([0, 1], dtype="<i8"),
                  validation_rows=np.array([2, 3], dtype="<i8"),
                  holdout_rows=np.array([4, 5], dtype="<i8"))
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, values in arrays.items():
            member = io.BytesIO()
            np.lib.format.write_array(member, values, version=(1, 0), allow_pickle=False)
            entry = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            # Match the shipped archive regardless of the generating host OS.
            entry.create_system = 0
            entry.compress_type = zipfile.ZIP_STORED
            archive.writestr(entry, member.getvalue())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(output.getvalue())
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
