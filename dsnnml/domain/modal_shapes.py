"""Static modal MLP Shapes; coefficient preparation and field reconstruction are separate."""

from dsnnml.domain.modal_parameters import (
    DEFAULTS,
    modal_dimensions_valid,
    validate_modal_parameters,
)
from dsnnml.domain.shape_operations import ShapeError, dimension


def infer_modal(parameters, dimensions):
    unknown = set(parameters) - {"n_low", "hidden"}
    if unknown:
        raise ShapeError("模态Shape只接受n_low/hidden，不接受训练参数、n_high或派生定义。", "parameters." + sorted(unknown)[0])
    try:
        config = validate_modal_parameters(parameters)
    except ValueError as exc:
        low = parameters.get("n_low")
        key = "n_low" if type(low) is not int or not 1 <= low < 512 else "hidden"
        raise ShapeError("模态结构参数不符合既有合同：" + str(exc), "parameters." + key) from exc
    low, hidden = config["n_low"], config["hidden"]
    features = dimensions.get("features", 4096)
    if type(features) is not int or not 1 <= features <= 4096:
        raise ShapeError("features须为1～4096的全场维数；不读取POD基底。", "task_dimensions.features")
    maximum = min(features, 512)
    if low >= maximum:
        raise ShapeError("全场维数不足以保留大于n_low的POD阶数。", "task_dimensions.features")
    rank = dimensions.get("pod_modes", "R")
    if rank != "R" and not modal_dimensions_valid(low, rank, features):
        raise ShapeError("pod_modes须为实际POD阶数R或n_low＜阶数≤min(features,512)的整数。", "task_dimensions.pod_modes")
    high = "Q" if rank == "R" else rank - low
    leading = [dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")]
    if "sequence_length" in dimensions:
        leading.append(dimension(dimensions["sequence_length"], "T", "task_dimensions.sequence_length"))
    shape, layers = leading + [low], []
    for index, operation, width, count in (
        (0, "Linear", hidden, (low + 1) * hidden),
        (1, "GELU", hidden, 0),
        (2, "Linear", hidden, (hidden + 1) * hidden),
        (3, "GELU", hidden, 0),
        (4, "Linear", high, None if high == "Q" else (hidden + 1) * high)):
        output = leading + [width]
        row = dict(index=index, module_path="net." + str(index), operation=operation, operation_kind="module",
            call_group="ModalTruncationCompensator.forward", input_shape=list(shape), output_shape=list(output),
            input_source="input_shapes.low_coefficients" if not layers else f"layers[{index - 1}].output_shape",
            shape_status="data_dependent" if width == "Q" else "symbolic" if any(isinstance(v, str) for v in output) else "exact",
            parameter_count=count, source_field="task_dimensions.pod_modes" if index == 4 else "parameters.hidden")
        if operation == "Linear":
            row["parameter_shapes"] = {f"net.{index}.weight": [width, shape[-1]], f"net.{index}.bias": [width]}
        layers.append(row)
        shape = output
    symbols = {key: text for key, text in (("B", "调用批量，不是训练batch_size。"), ("T", "可选前导序列轴；MLP逐末轴作用，无时序状态。")) if key in leading}
    dependencies = {}
    if rank == "R":
        dependencies = {"R": f"上游固定POD实际保留阶数尚未声明，{low}＜R≤{maximum}；不自动拟合或默认选阶。",
                        "Q": f"待预测高阶系数数Q=R−{low}，1≤Q≤{maximum-low}；不是完整POD秩或场维数。"}
        symbols.update(dependencies)
    return dict(input_shapes={"low_coefficients": leading + [low]}, output_shapes={"high_coefficients": shape},
        layers=layers, parameter_count=None if high == "Q" else sum(row["parameter_count"] for row in layers),
        definition_sha256=None, intermediate_shapes={}, buffer_shapes={}, symbols=symbols, data_dependencies=dependencies,
        shape_status="data_dependent" if dependencies else "symbolic" if symbols else "exact",
        limitations=[f"真实网络为Linear/GELU/Linear/GELU/Linear，两个同宽隐藏层，默认hidden={DEFAULTS['hidden']}；无残差、Dropout或归一化层。",
                     "解释ModalTruncationCompensator.forward，不是训练包装器、ONNX物理包装或全场重构；输出仅高阶R−n_low个系数。",
                     "n_low是前n_low列，目标是同一POD基底其余列；不接受用户另指定n_high、不重新拟合POD，不开放自定义架构定义。",
                     "未知POD秩时末层及总参数数为null，不能显示0或按默认阶数估算；隐藏层计数仍精确。",
                     "features可选，只用于已有POD秩上界；省略使用现有4096数据维上限，不声明实际场维数；数据样本/元素预算仍由数据校验负责。",
                     "可选序列维是该MLP接受的前导轴，不表示生产已支持新的序列数据合同；生产监督仍是固定基底的二维样本。",
                     "数据方仍须保证基底/均值/模态顺序一致及训练分区来源；Shape不验证正交性、无泄漏、数据或父制品身份。"])
