"""Build the controlled CNN contract without changing the built-in encoder."""

from dataclasses import dataclass

import torch.nn as nn

from dsnnml.domain.cnn_architecture import validate_cnn_design_parameters
from dsnnml.domain.cnn_geometry import kernel_shape, spatial_dimension
from dsnnml.models.cnn_field import CNNFieldConfig, CNNFieldEncoder


@dataclass
class DesignedCNNConfig:
    in_channels: int
    n_outputs: int
    component_definition: dict


class DesignedCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        architecture = config.component_definition["architecture"]
        dimension = spatial_dimension({"component_definition": config.component_definition})
        conv = getattr(nn, f"Conv{dimension}d")
        norm = getattr(nn, f"BatchNorm{dimension}d")
        activation = {"relu": lambda: nn.ReLU(inplace=True), "tanh": nn.Tanh}
        blocks = []
        width = config.in_channels
        for block in architecture["blocks"]:
            out, kernel = block["out_channels"], kernel_shape(block["kernel_size"], dimension)
            blocks.append(conv(width, out, kernel, padding=tuple(k // 2 for k in kernel)))
            if block["batch_norm"]:
                blocks.append(norm(out))
            blocks.append(activation[block["activation"]]())
            width = out
        self.conv = nn.Sequential(*blocks)
        pool = "AdaptiveAvgPool" if architecture["global_pool"] == "avg" else "AdaptiveMaxPool"
        self.pool = getattr(nn, f"{pool}{dimension}d")(1)
        self.feature_dim = width
        head = architecture["head"]
        layers = []
        for out in head["hidden_dims"]:
            layers.extend([nn.Linear(width, out), activation[head["activation"]]()])
            if head["dropout"]:
                layers.append(nn.Dropout(head["dropout"]))
            width = out
        layers.append(nn.Linear(width, config.n_outputs))
        self.head = nn.Sequential(*layers)

    def encode(self, x):
        return self.pool(self.conv(x)).flatten(1)

    def forward(self, x):
        return self.head(self.encode(x))


def build_cnn_model(parameters):
    """The only service construction seam; validation precedes allocation."""
    definition = validate_cnn_design_parameters(parameters)
    dimensions = dict(in_channels=len(parameters["input_variables"]), n_outputs=len(parameters["output_variables"]))
    if definition is not None:
        return DesignedCNN(DesignedCNNConfig(component_definition=definition, **dimensions))
    return CNNFieldEncoder(CNNFieldConfig(channels=parameters["channels"], kernel_size=parameters["kernel_size"], **dimensions))
