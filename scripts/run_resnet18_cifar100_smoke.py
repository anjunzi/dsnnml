"""One CPU epoch and ONNX verification on the fixed training-only CIFAR subset."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def run(data: Path, output: Path) -> Path:
    import onnx  # native initialization order
    import onnxruntime as ort
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from dsnnml.models.resnet_image import ResNet18ImageClassifier

    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((data.parent / "benchmark_manifest.json").read_bytes())
    # Keep the bytes behind the reported identity through validation/training;
    # a later replacement of the path must not become a different dataset.
    payload = data.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if (digest != manifest["sha256"] or manifest["source_split"] != "official_train"
            or manifest["official_test_used"] is not False):
        raise ValueError("CIFAR-100 subset does not match its training-only manifest")
    with np.load(io.BytesIO(payload), allow_pickle=False) as bundle:
        images, labels, split, indices = (bundle[name] for name in ("images", "labels", "split", "source_indices"))
    if (images.shape != (1000, 3, 32, 32) or images.dtype != np.uint8
            or labels.shape != (1000,) or labels.dtype != np.int64 or not np.all((labels >= 0) & (labels < 100))
            or split.shape != (1000,) or split.dtype != np.uint8 or not np.all(split < 3)
            or indices.shape != (1000,) or indices.dtype != np.int32 or not np.all((indices >= 0) & (indices < 5000))
            or len(np.unique(indices)) != 1000
            or any(not np.all(np.bincount(labels[split == n], minlength=100) == count)
                   for n, count in enumerate((8, 1, 1)))):
        raise ValueError("CIFAR-100 requires exactly 10 unique training images per class, split 8/1/1")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(31)
    model = ResNet18ImageClassifier()
    optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
    train = TensorDataset(torch.from_numpy(images[split == 0]), torch.from_numpy(labels[split == 0]))
    for x, y in DataLoader(train, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(31)):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite image classification loss")
        loss.backward()
        optimizer.step()
    model.eval()
    model_path = output / "resnet18_cifar100.onnx"
    example = torch.from_numpy(images[:1])
    torch.onnx.export(model, example, str(model_path), input_names=["images"], output_names=["logits"],
                      dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    onnx.checker.check_model(str(model_path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        for size in (1, 2, 4):
            actual, = session.run(["logits"], {"images": images[:size]})
            np.testing.assert_allclose(actual, model(torch.from_numpy(images[:size])).numpy(), rtol=2e-4, atol=1e-5)
        logits = model(torch.from_numpy(images[split == 2]))
        target = torch.from_numpy(labels[split == 2])[:, None]
        top5 = logits.topk(5, dim=1).indices.eq(target)
    summary = dict(protocol="cifar100-train-subset-smoke-v1", training_epochs=1, seed=31,
                   official_test_used=False, data_sha256=digest, smoke_holdout_rows=len(target),
                   top1=float(top5[:, 0].float().mean()), top5=float(top5.any(dim=1).float().mean()),
                   onnx_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(), batches_verified=[1, 2, 4],
                   service_http_registered=False)
    result = output / "smoke_report.json"
    with result.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(run(args.data, args.output))


if __name__ == "__main__":
    main()
