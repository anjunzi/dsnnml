"""Stream a bounded prefix of the official CIFAR-100 binary training archive."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

URL = "https://cave.cs.toronto.edu/kriz/cifar-100-binary.tar.gz"
RECORD = 3074
MAX_TRANSFER = 16 * 1024 * 1024
MAX_TRAIN_PREFIX = 5000


class BoundedReader:
    def __init__(self, stream):
        self.stream, self.bytes_read = stream, 0

    def read(self, size):
        if size < 0 or self.bytes_read + size > MAX_TRANSFER:
            raise ValueError("CIFAR-100 prefix exceeded the transfer budget")
        chunk = self.stream.read(size)
        self.bytes_read += len(chunk)
        return chunk


def sample(stream, output: Path) -> Path:
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    source = BoundedReader(stream)
    pixels = np.empty((100, 10, 3, 32, 32), dtype=np.uint8)
    indices = np.empty((100, 10), dtype=np.int32)
    counts = [0] * 100
    total = 0
    with tarfile.open(fileobj=source, mode="r|gz") as archive:
        for member in archive:
            if member.name != "cifar-100-binary/train.bin":
                if member.size > 65536:
                    raise ValueError("CIFAR training was not first; refusing to consume another image split")
                continue
            if not member.isfile() or member.size != 50000 * RECORD:
                raise ValueError("unexpected CIFAR-100 training member")
            with archive.extractfile(member) as train:
                for i in range(MAX_TRAIN_PREFIX):
                    record = train.read(RECORD)
                    if len(record) != RECORD or record[0] >= 20 or record[1] >= 100:
                        raise ValueError("invalid CIFAR-100 record")
                    label = record[1]
                    slot = counts[label]
                    if slot == 10:
                        continue
                    pixels[label, slot] = np.frombuffer(record, dtype=np.uint8, offset=2).reshape(3, 32, 32)
                    indices[label, slot] = i
                    counts[label] += 1
                    total += 1
                    if total == 1000:
                        break
            break
    if total != 1000:
        raise ValueError("bounded training prefix did not include ten examples of every fine label")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "cifar100_train_1000.npz"
    np.savez_compressed(path, images=pixels.reshape(1000, 3, 32, 32),
                        labels=np.repeat(np.arange(100, dtype=np.int64), 10),
                        source_indices=indices.reshape(-1),
                        split=np.tile(np.array([0] * 8 + [1, 2], dtype=np.uint8), 100))
    manifest = dict(source=URL, source_member="cifar-100-binary/train.bin", source_split="official_train",
                    sampling="first 10 records for each fine label in official training order",
                    transfer_bytes=source.bytes_read, official_test_used=False, full_archive_saved=False,
                    images=1000, images_by_split=dict(train=800, validation=100, smoke_holdout=100),
                    layout="NCHW_RGB_uint8", fine_label_order=list(range(100)),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with (output / "benchmark_manifest.json").open("x", encoding="utf-8") as target:
        json.dump(manifest, target, indent=2)
        target.write("\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite an existing subset")
    with urlopen(URL, timeout=25) as stream:
        print(sample(stream, args.output))


if __name__ == "__main__":
    main()
