"""Static forward trace of the fixed CIFAR ResNet-18, including residual edges."""

from dsnnml.domain.shape_operations import ShapeError, dimension


def infer_image_shapes(parameters, dimensions):
    if parameters:
        raise ShapeError("ResNet-18结构固定；训练参数只属于生产订单。", "parameters")
    batch = dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")
    images = [batch, 3, 32, 32]
    values = {"input_shapes.images": images}
    layers = []
    status = "symbolic" if batch == "B" else "exact"

    def add(op, source, output=None, *, path=None, count=0, residual=None):
        before = values[source]
        shape = before if output is None else output
        index = len(layers)
        layers.append(dict(index=index, module_path=path, operation=op,
                           operation_kind="module" if path else "functional", input_shape=before,
                           output_shape=shape, input_source=source, parameter_count=count, shape_status=status,
                           source_field="component",
                           side_input_sources={"residual": residual} if residual else {},
                           side_input_shapes={"residual": values[residual]} if residual else {}))
        key = f"layers[{index}].output_shape"
        values[key] = shape
        return key

    source = add("CastFloat32", "input_shapes.images")
    source = add("DivideBy255", source)
    source = add("Conv2d", source, [batch, 64, 32, 32], path="stem.0", count=3 * 64 * 9)
    source = add("BatchNorm2d", source, path="stem.1", count=128)
    source = add("ReLU", source, path="stem.2")
    for index, channels in enumerate((64, 64, 128, 128, 256, 256, 512, 512)):
        _, incoming, width, _ = values[source]
        width = width if incoming == channels else width // 2
        shape = [batch, channels, width, width]
        base = f"layers.{index}"
        if incoming == channels:
            residual = add("Identity", source, path=base + ".shortcut")
        else:
            residual = add("Conv2d", source, shape, path=base + ".shortcut.0", count=incoming * channels)
            residual = add("BatchNorm2d", residual, path=base + ".shortcut.1", count=2 * channels)
        source = add("Conv2d", source, shape, path=base + ".conv1", count=incoming * channels * 9)
        source = add("BatchNorm2d", source, path=base + ".bn1", count=2 * channels)
        source = add("ReLU", source)
        source = add("Conv2d", source, path=base + ".conv2", count=channels * channels * 9)
        source = add("BatchNorm2d", source, path=base + ".bn2", count=2 * channels)
        source = add("Add", source, residual=residual)
        source = add("ReLU", source)
    source = add("AdaptiveAvgPool2d", source, [batch, 512, 1, 1], path="pool")
    source = add("Flatten", source, [batch, 512])
    source = add("Linear", source, [batch, 100], path="head", count=512 * 100 + 100)
    return dict(input_shapes={"images": images}, output_shapes={"logits": values[source]}, layers=layers,
                input_dtypes={"images": "uint8"}, output_dtypes={"logits": "float32"},
                parameter_count=sum(layer["parameter_count"] for layer in layers),
                symbols={"B": "调用批量，与训练batch_size无关。"} if batch == "B" else {},
                limitations=["原始uint8 RGB NCHW输入，网络内部转换为float32并除以255，输出100类logits。",
                             "只解释固定结构；不证明模型权重、数值表现或生产准入。"])
