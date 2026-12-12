"""Select the established TorchScript exporter without patching global Torch."""

import inspect


def torchscript_export(*args, **kwargs):
    """Torch 2.4 has no dynamo keyword; later runtimes must opt out explicitly."""
    import torch

    if kwargs.get("dynamo", False) is not False:
        raise ValueError("DSNNML requires the TorchScript ONNX exporter")
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    else:
        kwargs.pop("dynamo", None)
    return torch.onnx.export(*args, **kwargs)
