import io
import json
import tarfile

import numpy as np
import pytest

from scripts.prepare_cifar100_subset import RECORD, sample
from scripts.run_annulus_field_benchmark import prepare


def test_cifar_reads_balanced_training_prefix_only(tmp_path):
    import gzip
    import itertools

    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb") as gz:
        # Intentionally incomplete tail: success requires stopping after the
        # selected prefix; the archive claims the official training size.
        member = tarfile.TarInfo("cifar-100-binary/train.bin")
        member.size = 50000 * RECORD
        gz.write(member.tobuf())
        for rank, label in itertools.product(range(10), range(100)):
            gz.write(bytes((label % 20, label)) + bytes((rank,)) * 3072)
        # tarfile's block buffer can read ahead within the training member.
        gz.write(b"\0" * 20000)
    raw.seek(0)
    result = sample(raw, tmp_path / "subset")
    with np.load(result, allow_pickle=False) as data:
        assert data["images"].shape == (1000, 3, 32, 32)
        assert data["images"].dtype == np.uint8
        np.testing.assert_array_equal(np.bincount(data["labels"]), np.full(100, 10))
        np.testing.assert_array_equal(np.bincount(data["split"]), [800, 100, 100])
        assert data["source_indices"][999] == 999 and data["images"][19, 0, 0, 0] == 9
    assert not json.loads((result.parent / "benchmark_manifest.json").read_bytes())["official_test_used"]


def test_cifar_refuses_other_large_image_member(tmp_path):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as archive:
        member = tarfile.TarInfo("cifar-100-binary/test.bin")
        member.size = 65537
        archive.addfile(member, io.BytesIO(b"\0" * member.size))
    raw.seek(0)
    with pytest.raises(ValueError, match="another image split"):
        sample(raw, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()


def test_annulus_links_both_ports_to_same_reference_without_unrelated_pinn(tmp_path):
    path = prepare(tmp_path / "annulus", 32)
    request = json.loads(path.read_bytes())
    assert [node["component"] for node in request["recipe_snapshot"]["nodes"]] == [
        "PODReducer", "GNNTopologyModel", "PODDecoder",
    ]
    bindings = request["data_bindings"]
    assert bindings["pod.snapshots"] == bindings["network.conditions"]
    with np.load(path.parent / "annulus_reference.npz", allow_pickle=False) as data:
        assert data["conditions"].shape == (32, 4) and data["fields"].shape == (32, 512)
        a, _, c, d = data["conditions"][0]
        assert data["fields"][0, 0] == pytest.approx(.35 * (a + .45 * c * d))


def test_resnet18_contract_forward_backward():
    import torch

    from dsnnml.models.resnet_image import ResNet18ImageClassifier

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = ResNet18ImageClassifier()
        logits = model(torch.zeros(2, 3, 32, 32, dtype=torch.uint8))
        assert logits.shape == (2, 100) and torch.isfinite(logits).all()
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 99])).backward()
        assert model.head.weight.grad is not None
    finally:
        torch.set_num_threads(previous)
