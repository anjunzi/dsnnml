"""Pure dimension validation and typed functional-call Shape records."""

MAX_DIMENSION = 1_000_000


class ShapeError(ValueError):
    def __init__(self, message, field, code="SHAPE_INPUT_INVALID"):
        super().__init__(message)
        self.field, self.code = field, code


def dimension(value, symbol, field, minimum=1):
    if value == symbol and type(value) is str:
        return value
    if type(value) is not int or not minimum <= value <= MAX_DIMENSION:
        raise ShapeError(f"维度必须为{minimum}～{MAX_DIMENSION}的整数或符号{symbol}。", field)
    return value


class FunctionalShapes:
    """Record real tensor operations, including branch sources and complex dtype."""

    def __init__(self, inputs, buffers, input_dtypes, buffer_dtypes, group):
        self.values = {**{"input_shapes." + key: list(value) for key, value in inputs.items()},
                       **{"buffer_shapes." + key: list(value) for key, value in buffers.items()}}
        self.dtypes = {**{"input_shapes." + key: value for key, value in input_dtypes.items()},
                       **{"buffer_shapes." + key: value for key, value in buffer_dtypes.items()}}
        self.layers = []
        self.group = group

    def add(self, operation, shape, source=None, *, dtype, field, side=None):
        side = side or {}
        incoming = [] if source is None else self.values[source]
        sides = {key: list(self.values[ref]) for key, ref in side.items()}
        axes = incoming + list(shape) + [v for value in sides.values() for v in value]
        status = "data_dependent" if "R" in axes else "symbolic" if any(isinstance(v, str) for v in axes) else "exact"
        index = len(self.layers)
        self.layers.append(dict(index=index, operation=operation, operation_kind="functional", module_path=None,
            input_source=source, input_shape=list(incoming), output_shape=list(shape), input_dtype=self.dtypes.get(source),
            output_dtype=dtype, side_input_sources=dict(side), side_input_shapes=sides,
            side_input_dtypes={key: self.dtypes[ref] for key, ref in side.items()},
            call_group=self.group, parameter_count=0, shape_status=status, source_field=field))
        ref = f"layers[{index}].output_shape"
        self.values[ref], self.dtypes[ref] = list(shape), dtype
        return ref
