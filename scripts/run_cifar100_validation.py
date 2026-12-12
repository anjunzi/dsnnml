"""Select a small ResNet-18 candidate on validation only, without scoring holdout."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef
from scripts.verify_etth1_transfer import write_json

SHA256 = "576e96e0a02c151ce0a900abf46a48092ea9608a0fb2d35d1860f8238df66d1c"
SCHEDULE = {"lr-003": .003, "lr-010": .01}
EPOCHS, SEED, BATCH = 2, 31, 32


def winner(rows):
    if set(rows) != set(SCHEDULE):
        raise ValueError("selection requires both frozen candidates")
    for row in rows.values():
        if not math.isfinite(row["validation_cross_entropy"]) or row["validation_cross_entropy"] < 0:
            raise ValueError("invalid validation cross entropy")
    return min(rows, key=lambda name: (rows[name]["validation_cross_entropy"], name))


def validation_metrics(logits, y):
    if (logits.shape != (len(y), 100) or not len(y) or not np.isfinite(logits).all()
            or not np.isin(y, np.arange(100)).all()):
        raise ValueError("invalid classification validation output")
    logits = logits.astype(np.float64)
    top = np.argsort(-logits, axis=1, kind="stable")[:, :5]
    shift = logits - logits.max(axis=1, keepdims=True)
    loss = np.log(np.exp(shift).sum(axis=1)) - shift[np.arange(len(y)), y]
    return dict(rows=len(y), top1=float((top[:, 0] == y).mean()), top5=float((top == y[:, None]).any(axis=1).mean()),
                validation_cross_entropy=float(loss.mean()))


def run(data, output):
    import onnx  # native initialization order
    import onnxruntime as ort
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from dsnnml.export.torchscript import torchscript_export
    from dsnnml.models.resnet_image import ResNet18ImageClassifier
    from dsnnml.service.image_dataset import read_image_dataset

    source = ArtifactRef("cifar100-official-train-1000-v1", data.resolve(strict=True).as_uri(), "dataset", "npz",
                         "sha256:" + SHA256, "v1-" + SHA256[:16], {"contract_id": "cifar100-train-subset-v1"})
    arrays, digest, _ = read_image_dataset(source)
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="cifar100-validation-only-v1", dataset_sha256=digest,
        learning_rates=SCHEDULE, max_epochs=EPOCHS, seed=SEED, batch_size=BATCH, optimizer="sgd-momentum-0.9",
        primary="validation_cross_entropy", epoch_tie_break="earliest", candidate_tie_break="candidate_id",
        smoke_holdout_scored=False, official_test_used=False))
    masks = [arrays["split"] == index for index in (0, 1)]
    train, val = [TensorDataset(torch.from_numpy(arrays["images"][mask]), torch.from_numpy(arrays["labels"][mask]))
                  for mask in masks]
    validation_x, validation_y = val.tensors
    torch.set_num_threads(1)
    rows, incumbent, best_model = {}, None, None
    for name, lr in SCHEDULE.items():
        torch.manual_seed(SEED)
        model = ResNet18ImageClassifier()
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=.9)
        batches = DataLoader(train, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(SEED))
        history, best_weights = [], None
        best_epoch = None
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for x, y in batches:
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(model(x), y)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite classification training loss")
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                observed = validation_metrics(model(validation_x).numpy(), validation_y.numpy())
            if best_epoch is None or observed["validation_cross_entropy"] < history[best_epoch - 1]["validation_cross_entropy"]:
                best_epoch = epoch
                best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
            history.append(observed)
        row = dict(**history[best_epoch - 1], learning_rate=lr, best_epoch=best_epoch, history=history)
        rows[name] = row
        if incumbent is None or (row["validation_cross_entropy"], name) < (rows[incumbent]["validation_cross_entropy"], incumbent):
            incumbent = name
            model.load_state_dict(best_weights)
            best_model = model.eval()
    selected = winner(rows)
    if selected != incumbent:
        raise ValueError("chosen weights disagree with validation ranking")

    path = output / "selected.onnx"
    torchscript_export(best_model, validation_x[:1], str(path), opset_version=17, dynamo=False,
        input_names=["images"], output_names=["logits"], dynamic_axes={key: {0: "batch"} for key in ("images", "logits")})
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    runtime = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        for size in (1, 2, 4):
            actual, = runtime.run(["logits"], {"images": validation_x[:size].numpy()})
            np.testing.assert_allclose(actual, best_model(validation_x[:size]).numpy(), rtol=2e-4, atol=1e-5)
    logits = np.concatenate([runtime.run(["logits"], {"images": x.numpy()})[0] for x in validation_x.split(BATCH)])
    check = validation_metrics(logits, validation_y.numpy())
    if not math.isclose(check["validation_cross_entropy"], rows[selected]["validation_cross_entropy"], abs_tol=1e-5):
        raise ValueError("ONNX validation loss differs from the frozen winner")
    report = output / "selection_report.json"
    write_json(report, dict(status="validation_only", candidates=rows, selected=selected,
        protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(), dataset_sha256=digest,
        onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), verified_batches=[1, 2, 4],
        train_rows=len(train), onnx_validation=check, smoke_holdout_scored=False, official_test_used=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.data, args.output))
