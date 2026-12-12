"""Export-only CPU regression: no training, five-step nonzero-state parity."""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from dsnnml.export.onnx_exporter import ONNXExportConfig, ONNXExporter
from dsnnml.export.step_wrapper import ONNXStepWrapper
from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig


@pytest.mark.parametrize("widths", [[8], [8, 4]])
def test_state_axes_and_batch_state_feedback(tmp_path, widths):
    torch.manual_seed(71)
    model = LSTMBlackbox(LSTMBlackboxConfig(input_dim=2, output_dim=2, hidden_dims=widths,
        seq_len=4, dropout=0, input_mean=[10., 20.], input_std=[2., 3.],
        output_mean=[100., 1e-5], output_std=[5., 2e-6])).eval()
    report = ONNXExporter(ONNXExportConfig(simplify=False, export_training_model=False)).export(model, tmp_path)
    path = Path(report.step_model_path)
    graph = onnx.load(path).graph
    for value in list(graph.input) + list(graph.output):
        dims = [d.dim_param if d.dim_param else d.dim_value for d in value.type.tensor_type.shape.dim]
        if value.name.startswith(("h_", "c_")):
            assert dims == [1, "batch", widths[int(value.name.split("_")[1])]]
        else:
            assert dims == ["batch", 2]
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    wrapper = ONNXStepWrapper(model).eval()
    for batch in (1, 2, 4):
        states = [torch.randn(1, batch, width) * .2 for width in widths for _ in range(2)]
        ort_states = [s.numpy().copy() for s in states]
        for _ in range(5):
            inputs = torch.randn(batch, 2) + torch.tensor([10., 20.])
            with torch.no_grad():
                expected = wrapper(inputs, *states)
            actual = session.run(None, dict(zip(wrapper.input_names(), [inputs.numpy()] + ort_states)))
            per_sample = [session.run(None, dict(zip(wrapper.input_names(),
                [inputs[i:i+1].numpy()] + [s[:, i:i+1] for s in ort_states]))) for i in range(batch)]
            for index, (pred, reference) in enumerate(zip(actual, expected)):
                np.testing.assert_allclose(pred, reference.numpy(), rtol=2e-6, atol=1e-7)
                individual = np.concatenate([row[index] for row in per_sample], axis=0 if index == 0 else 1)
                np.testing.assert_allclose(pred, individual, rtol=2e-6, atol=1e-7)
            states, ort_states = list(expected[1:]), actual[1:]
