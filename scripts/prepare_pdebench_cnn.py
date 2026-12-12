"""Prepare a small Darcy coefficient-grid to solution-mean CNN benchmark."""

import argparse
import hashlib
import io
import json
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_URL = "https://darus.uni-stuttgart.de/api/access/datafile/133219"
OFFICIAL_MD5 = "81694ed31306ff2e5f6b76349b0b4389"
COUNTS = {"train": 64, "validation": 16, "test": 16}
ROWS = sum(COUNTS.values())
GRID, POOL = 128, 4
TARGET = "solution_spatial_mean"
BLOCK_BYTES = 1024 * 1024
REMOTE_BUDGET = 48 * BLOCK_BYTES
MAX_LOCAL_SOURCE_BYTES = 2**31 - 1


class OfficialRangeReader(io.RawIOBase):
    """Bounded read-only access to the official HDF5 object, never full-file GET."""

    def __init__(self):
        self.position = self.downloaded = 0
        self.size, self.etag, self.url = None, None, OFFICIAL_URL
        self.blocks = {}
        self._block(0)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset + {0: 0, 1: self.position, 2: self.size}[whence]
        if position < 0:
            raise ValueError("negative HDF5 file offset")
        self.position = position
        return position

    def _block(self, start):
        if start in self.blocks:
            return self.blocks[start]
        stop = min(start + BLOCK_BYTES, self.size or start + BLOCK_BYTES) - 1
        if self.downloaded + stop - start + 1 > REMOTE_BUDGET:
            raise ValueError("official HDF5 subset exceeded the download budget")
        headers = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
        if self.etag is not None:
            headers["If-Match"] = self.etag
        try:
            with urlopen(Request(self.url, headers=headers), timeout=25) as response:
                url = urlsplit(response.geturl())
                tag = response.headers.get("ETag")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if (response.status != 206 or match is None or url.scheme != "https"
                        or url.hostname not in {"darus.uni-stuttgart.de", "s3.tik.uni-stuttgart.de"}
                        or not tag or tag.startswith("W/")):
                    raise ValueError("official server did not return a pinned HTTPS byte range")
                lower, upper, total = map(int, match.groups())
                if (lower != start or upper != min(stop, total - 1) or not 0 < total < 2**31
                        or upper < lower or (self.size is not None and (total != self.size or tag != self.etag))):
                    raise ValueError("official object identity or returned byte range changed")
                body = response.read(upper - lower + 2)
                if len(body) != upper - lower + 1:
                    raise ValueError("incomplete official byte range")
                self.size, self.etag, self.url = total, tag, response.geturl()
        except OSError:
            raise RuntimeError("official HDF5 byte-range request failed") from None
        self.downloaded += len(body)
        self.blocks[start] = body
        return body

    def readinto(self, buffer):
        target = memoryview(buffer).cast("B")
        filled = 0
        while filled < len(target) and self.position < self.size:
            start = self.position // BLOCK_BYTES * BLOCK_BYTES
            block = self._block(start)
            offset = self.position - start
            count = min(len(target) - filled, len(block) - offset)
            target[filled:filled + count] = block[offset:offset + count]
            self.position += count
            filled += count
        return filled


def extract_hdf5(stream, *, start=0, stop=ROWS):
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= 10000 or stop - start > ROWS:
        raise ValueError("Darcy HDF5 slice must be bounded to at most 96 source rows")
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("HDF5 conversion requires optional h5py in the benchmark environment") from exc
    with h5py.File(stream, "r") as data:
        if data["nu"].shape != (10000, GRID, GRID) or data["tensor"].shape != (10000, 1, GRID, GRID):
            raise ValueError("unexpected official Darcy HDF5 dimensions")
        return data["nu"][start:stop], data["tensor"][start:stop, 0]


def official_arrays(source):
    md5, sha256 = hashlib.md5(), hashlib.sha256()  # published repository checksum + local identity
    # A source file can be rewritten in place even while its handle is open.
    # Hash and parse one private snapshot; never reopen or parse the live input.
    with tempfile.TemporaryFile(mode="w+b", prefix="dsnnml-darcy-") as snapshot:
        total = 0
        with source.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                total += len(block)
                if total > MAX_LOCAL_SOURCE_BYTES:
                    raise ValueError("local Darcy source exceeds the snapshot budget")
                md5.update(block)
                sha256.update(block)
                snapshot.write(block)
        if md5.hexdigest() != OFFICIAL_MD5:
            raise ValueError("official Darcy beta1.0 file MD5 mismatch")
        snapshot.seek(0)
        inputs, solution = extract_hdf5(snapshot)
    return inputs, solution, dict(kind="pdebench_official_file", url=OFFICIAL_URL,
                                  md5=md5.hexdigest(), sha256=sha256.hexdigest())


def remote_arrays():
    with OfficialRangeReader() as source:
        inputs, solution = extract_hdf5(source)
        return inputs, solution, dict(kind="pdebench_official_ranged_subset", url=OFFICIAL_URL,
            bytes_downloaded=source.downloaded, object_bytes=source.size, etag=source.etag,
            full_file_md5_verified=False)


def synthetic_arrays():
    rng = np.random.default_rng(37)
    coarse = rng.uniform(.5, 2., (ROWS, GRID // POOL, GRID // POOL)).astype(np.float32)
    inputs = coarse.repeat(POOL, axis=1).repeat(POOL, axis=2)
    axis = np.sin(np.pi * (np.arange(GRID) + .5) / GRID)
    solution = (axis[None, :, None] * axis[None, None, :] / inputs).astype(np.float32)
    return inputs, solution, dict(kind="synthetic_fixture", seed=37)


def grid_and_mean(inputs, solution, count):
    if type(count) is not int or not 1 <= count <= ROWS:
        raise ValueError("Darcy conversion requires a bounded positive row count")
    for name, array in (("nu", inputs), ("tensor", solution)):
        if (array.shape != (count, GRID, GRID) or array.dtype.kind not in "fiu"
                or not np.isfinite(array).all() or np.abs(array.astype(np.float64)).max() > np.finfo(np.float32).max):
            raise ValueError(f"invalid Darcy {name} array")
    if np.any(inputs <= 0):
        raise ValueError("Darcy coefficient must be positive")
    n = GRID // POOL
    grids = inputs.reshape(count, n, POOL, n, POOL).mean(axis=(2, 4), dtype=np.float64).astype(np.float32)[:, None]
    targets = solution.mean(axis=(1, 2), dtype=np.float64).astype(np.float32)[:, None]
    return grids, targets


def adapt(inputs, solution):
    grids, targets = grid_and_mean(inputs, solution, ROWS)
    arrays, ranges = {}, {}
    start = 0
    for split, count in COUNTS.items():
        end = start + count
        arrays[split + "_grids"], arrays[split + "_targets"] = grids[start:end], targets[start:end]
        ranges[split] = [start, end]
        start = end
    return arrays, ranges


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(output, source=None, *, remote=False):
    inputs, solution, provenance = remote_arrays() if remote else (
        synthetic_arrays() if source is None else official_arrays(source))
    arrays, ranges = adapt(inputs, solution)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "darcy_mean_grids.npz"
    np.savez_compressed(dataset, **arrays)
    sha = hashlib.sha256(dataset.read_bytes()).hexdigest()
    order = json.loads((ROOT / "sample_data/minimal_cnn_field/production_order.local.json").read_bytes())
    graph = order["recipe_snapshot"]
    graph.update(graph_id="pdebench-darcy-mean-v1", name="Darcy coefficient grid to spatial mean")
    graph["metadata"]["note"] = "Scalar solution-mean regression, not dense field prediction"
    params = graph["nodes"][0]["parameters"]
    params.update(input_variables=["darcy_coefficient"], output_variables=[TARGET],
                  grid_height=GRID // POOL, grid_width=GRID // POOL, epochs=4, channels=[4, 8])
    order.update(name=graph["name"], initialization_policy="fresh", idempotency_key="darcy-mean-" + sha[:16],
                 delivery_options={"onnx_simplify": False, "fmu_readiness_check": False})
    order["data_bindings"]["cnn.training_data"] = dict(artifact_id="darcy-mean-" + sha[:16],
        uri=dataset.as_uri(), version="v1-" + sha[:16], checksum="sha256:" + sha, kind="dataset", format="npz",
        metadata=dict(contract_id="grid-supervised-v1", synthetic=provenance["kind"] == "synthetic_fixture"))
    write_json(output / "benchmark_manifest.json", dict(protocol="pdebench-darcy-mean-v1", source=provenance,
        dataset_sha256=sha, row_ranges=ranges, pooling="4x4 block mean in original axis order",
        target="full-resolution solution spatial mean", baseline="training target mean",
        full_field_prediction=False, official_leaderboard_split=False, parameters=params))
    request = output / "production_order.local.json"
    write_json(request, order)
    return request


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--source-hdf5", type=Path)
    origin.add_argument("--synthetic", action="store_true")
    origin.add_argument("--official-range", action="store_true", help="use a bounded HTTPS range read of the official file")
    args = parser.parse_args()
    print(prepare(args.output, args.source_hdf5, remote=args.official_range))
