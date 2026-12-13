"""Isolated classification training; CPU export and no resume policy."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.image_classification import COMPONENT, image_training_parameters
from dsnnml.service.compute_device import is_resolved_training_device
from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionResult, NodeRunnerRegistry

CARD_CONTRACT = "image-classifier-model-card-v1"


def build_image_worker_registry(component):
    """Explicit worker factory for internal qualification only."""
    if component != COMPONENT:
        raise ValueError("unsupported image worker component")
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, execute_image_classifier))
    return registry


def execute_image_classifier(context):
    runtime = context.runtime
    if context.component != COMPONENT or runtime is None or set(context.inputs) != {"training_data"}:
        raise ValueError("image execution requires its independent training_data node")
    if not is_resolved_training_device(runtime.device):
        raise ValueError("image execution requires a resolved CPU or CUDA device")
    if runtime.metadata.get("image_initialization_policy") != "fresh" or runtime.metadata.get("resume_source_run_id"):
        raise ValueError("image execution requires fresh initialization and does not support resume")
    if context.envelope is not None and context.envelope.output_ports != ("predictions",):
        raise ValueError("image execution requires the predictions output port")
    params = image_training_parameters(context.parameters)

    def check(point):
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested(point)

    check("image_start")
    destination = runtime.local_workspace() / "image_delivery"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("image delivery already exists; a fresh Run is required")

    import onnx  # noqa: I001 -- native initialization order
    import numpy as np
    import onnxruntime as ort
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from dsnnml.export.torchscript import torchscript_export
    from dsnnml.models.resnet_image import ResNet18ImageClassifier
    from dsnnml.service.image_dataset import read_image_dataset

    device = torch.device(runtime.device)
    source = context.inputs["training_data"]
    arrays, digest, size = read_image_dataset(source)
    split, pixels, labels = (arrays[k] for k in ("split", "images", "labels"))
    train, validation, holdout = [TensorDataset(torch.from_numpy(pixels[split == n]),
                                               torch.from_numpy(labels[split == n])) for n in range(3)]

    def batches(part, *, shuffle=False):
        return DataLoader(part, batch_size=params["batch_size"], shuffle=shuffle,
                          generator=torch.Generator().manual_seed(params["seed"]) if shuffle else None)

    def validation_loss(model):
        check("image_validation")
        model.eval()
        with torch.no_grad():
            total = sum(float(torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device), reduction="sum"))
                        for x, y in batches(validation))
        value = total / len(validation)
        if not math.isfinite(value):
            raise ValueError("nonfinite classification validation loss")
        return value

    # The supported backend is a dedicated worker; restore thread settings for
    # callers using the isolated executor directly during local verification.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(params["seed"])
            model = ResNet18ImageClassifier().to(device)
            optimizer = torch.optim.SGD(model.parameters(), lr=params["lr"], momentum=.9)
            training = batches(train, shuffle=True)
            history, best, selected = [], (math.inf, 0), None
            for epoch in range(1, params["epochs"] + 1):
                model.train()
                for x, y in training:
                    check("image_train_batch")
                    optimizer.zero_grad()
                    loss = torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device))
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite classification training loss")
                    loss.backward()
                    check("image_optimizer_step")
                    optimizer.step()
                score = validation_loss(model)
                history.append(score)
                if score < best[0]:
                    best, selected = (score, epoch), {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(selected)
        # Compare the selected weights and exported ONNX on the same CPU inputs.
        model.cpu().eval()
        with TemporaryDirectory(prefix=".image-delivery-", dir=destination.parent) as temporary:
            private = Path(temporary) / "payload"
            private.mkdir()
            model_path = private / "model.onnx"
            check("image_before_export")
            torchscript_export(model, validation.tensors[0][:1], str(model_path), opset_version=17, dynamo=False,
                               input_names=["images"], output_names=["logits"],
                               dynamic_axes={name: {0: "batch"} for name in ("images", "logits")})
            onnx.checker.check_model(str(model_path))
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
            input_, = session.get_inputs()
            output_, = session.get_outputs()
            if ((input_.name, input_.type, input_.shape) != ("images", "tensor(uint8)", ["batch", 3, 32, 32])
                    or (output_.name, output_.type, output_.shape) != ("logits", "tensor(float)", ["batch", 100])):
                raise ValueError("exported classification inference signature does not match the model card")
            with torch.no_grad():
                for batch in (1, 2, 4):
                    check("image_onnx_parity")
                    x = validation.tensors[0][:batch]
                    actual, = session.run(["logits"], {"images": x.numpy()})
                    np.testing.assert_allclose(actual, model(x).numpy(), rtol=2e-4, atol=1e-5)

            # Score only the selected ONNX. Holdout is never read by selection.
            hit1, hit5, support = (np.zeros(100, dtype=np.int64) for _ in range(3))
            for x, y in batches(holdout):
                check("image_holdout")
                logits, = session.run(["logits"], {"images": x.numpy()})
                if logits.shape != (len(y), 100) or not np.isfinite(logits).all():
                    raise ValueError("invalid classification logits")
                order = np.argsort(-logits, axis=1, kind="stable")[:, :5]
                target = y.numpy()
                np.add.at(support, target, 1)
                np.add.at(hit1, target, order[:, 0] == target)
                np.add.at(hit5, target, (order == target[:, None]).any(axis=1))
            summary = {"rows": int(support.sum()), "top1": float(hit1.sum() / support.sum()),
                       "top5": float(hit5.sum() / support.sum())}
            model_digest = "sha256:" + hashlib.sha256(model_path.read_bytes()).hexdigest()
            card = dict(schema_version=CARD_CONTRACT, job_id=runtime.run_id, component=COMPONENT,
                        architecture="resnet18-cifar32-v1", dataset=dict(contract_id=source.metadata["contract_id"],
                            artifact_id=source.artifact_id, version=source.version, checksum=digest, size_bytes=size,
                            source_provenance_verified=False),
                        training=dict(**params, initialization_policy="fresh", device=str(device), optimizer="sgd-momentum-0.9",
                                      selection="validation_cross_entropy", best_epoch=best[1], validation_loss=history,
                                      train_rows=len(train), validation_rows=len(validation)),
                        evaluation=dict(scope="local_smoke_holdout", official_test_evaluated=False,
                                        metrics=summary, by_class=[dict(class_id=i, support=int(support[i]),
                                            top1_correct=int(hit1[i]), top5_correct=int(hit5[i])) for i in range(100)]),
                        inference=dict(input=dict(name="images", dtype="uint8", shape=["batch", 3, 32, 32],
                                                  layout="NCHW_RGB"),
                                       output=dict(name="logits", dtype="float32", shape=["batch", 100],
                                                   class_id_order=list(range(100))),
                                       preprocessing="divide_by_255_embedded", verified_batches=[1, 2, 4]),
                        model=dict(file="model.onnx", checksum=model_digest, size_bytes=model_path.stat().st_size),
                        training_resume_supported=False, production_approved=False)
            (private / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")
            check("image_before_delivery_commit")
            # A single directory rename exposes model and card together. Do
            # not reuse an earlier delivery as training or recovery evidence.
            if destination.exists() or destination.is_symlink():
                raise FileExistsError("image delivery already exists")
            private.rename(destination)
    finally:
        torch.set_num_threads(threads)
    model_path = destination / "model.onnx"
    reference = ArtifactRef(artifact_id=runtime.run_id + ":image-model", uri=model_path.as_uri(), kind="model",
                            format="onnx", checksum=model_digest, version="v1")
    return NodeExecutionResult(metrics=summary, artifacts={"model": str(model_path), "base_card": str(destination / "card.json")},
                               output_artifacts={"predictions": reference},
                               outputs={"summary": dict(summary, best_epoch=best[1], model_card_contract=CARD_CONTRACT)})
