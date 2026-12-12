"""Read-only attribution of frozen reconstruction scores on known normal prefixes."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from scripts.diagnose_frozen_benchmarks import pinned, session
from scripts.diagnose_skab_prefix_stability import PROTOCOL_SHA, prefix_halves
from scripts.prepare_skab_benchmark import SENSORS, windows
from scripts.verify_etth1_transfer import sha, write_json
from scripts.verify_skab_new_experiments import CARD_SHA, MODEL_SHA, verify_blob

SNAPSHOT_SHA = "8415c72901a5a3b815606ce27a9ae06eb6600d4a9f411b77e57523998ace211a"


def attribution(values, reconstruction, onnx_scores):
    if (values.ndim != 3 or values.shape != reconstruction.shape or not len(values)
            or values.shape[2] != len(SENSORS) or onnx_scores.shape != (len(values),)
            or not all(np.isfinite(x).all() for x in (values, reconstruction, onnx_scores))):
        raise ValueError("invalid finite reconstruction arrays")
    errors = np.square(reconstruction.astype(np.float64) - values.astype(np.float64))
    channels = errors.mean(axis=(0, 1))
    aggregate = errors.mean(axis=(1, 2))
    np.testing.assert_allclose(aggregate, onnx_scores, rtol=1e-4, atol=1e-5)
    total = float(channels.sum())
    return dict(windows=len(values), max_score_difference=float(np.max(np.abs(aggregate - onnx_scores))),
        mean_score=float(aggregate.mean()), pytorch_onnx_parity=True,
        sensors=[dict(sensor=name, standardized_mse=float(error),
                      error_share=float(error / total) if total else None)
                 for name, error in zip(SENSORS, channels)])


def run(candidate, prior, output):
    import torch

    from dsnnml.models.transformer_anomaly import (
        TransformerAnomalyConfig,
        TransformerAnomalyDetector,
    )
    from dsnnml.service.anomaly_snapshot import validate_anomaly_snapshot

    torch.set_num_threads(1)
    job = candidate / "epochs-2/runs/069de2c373b7"
    protocol = json.loads(pinned(prior / "protocol.json", PROTOCOL_SHA))
    card = json.loads(pinned(job / "card.json", CARD_SHA))
    snapshot = torch.load(io.BytesIO(pinned(job / "anomaly/transformer_anomaly.pt", SNAPSHOT_SHA)),
                          map_location="cpu", weights_only=True)
    model = TransformerAnomalyDetector(TransformerAnomalyConfig(**snapshot["config"])).eval()
    state = validate_anomaly_snapshot(snapshot, snapshot["config"], list(SENSORS), model.state_dict())
    model.load_state_dict(state, strict=True)
    for key in ("mean", "scale"):
        np.testing.assert_array_equal(snapshot["normalization_" + key].numpy(), card["normalization"][key])
    runtime = session(pinned(job / "onnx/blackbox_step.onnx", MODEL_SHA))
    results = {}
    for name, identity in protocol["files"].items():
        raw = (prior / "raw" / Path(name).name).read_bytes()
        verify_blob(raw, identity["size"], identity["git_blob"])
        frame, _ = prefix_halves(raw)
        x, _ = windows(frame, True)
        observed, = runtime.run(None, {"windows": x.reshape(len(x), -1)})
        normalized = (torch.from_numpy(x) - snapshot["normalization_mean"]) / snapshot["normalization_scale"]
        with torch.no_grad():
            reconstruction = model(normalized).numpy()
        results[name] = dict(source_sha256=sha(raw), **attribution(normalized.numpy(), reconstruction, observed[:, 0]))
    output.mkdir(parents=True, exist_ok=False)
    result = output / "diagnostic.json"
    write_json(result, dict(protocol="skab-normal-prefix-reconstruction-v1", model_sha256=MODEL_SHA,
        snapshot_sha256=SNAPSHOT_SHA, card_sha256=CARD_SHA, prior_protocol_sha256=PROTOCOL_SHA,
        raw_prefix=[0, 256], suffix_parsed=False, training_performed=False,
        normalization_changed=False, threshold_changed=False, experiments=results,
        scope="previously_used_normal_prefixes_only_not_independent_acceptance",
        limitation="Error shares describe reconstruction residuals, not causal sensor fault probabilities."))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("candidate", "prior", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args()
    print(run(args.candidate, args.prior, args.output))
