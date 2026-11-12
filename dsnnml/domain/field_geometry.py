"""Integer split geometry shared by field execution and static graph explanation."""

import math

MAX_FIELD_BYTES = 64 * 1024 * 1024
MAX_FIELD_WINDOWS = 100_000


def field_split_sizes(rows, train_ratio, val_ratio):
    train = int(rows * train_ratio)
    validation = int(rows * val_ratio)
    return train, validation, rows - train - validation


def field_sequence_plans(rows, sequence_length, stride, *, max_windows=MAX_FIELD_WINDOWS):
    """Existing condition-to-field windows (same-time labels, not next-step)."""
    if (type(rows) is not int or rows < 12 or type(sequence_length) is not int or sequence_length < 1
            or type(stride) is not int or stride < 1):
        raise ValueError("field row count and window parameters must be valid integers")
    if rows > MAX_FIELD_BYTES // 4:
        raise ValueError("field row count exceeds byte budget")
    train_stop = math.floor(rows * .7)
    validation_stop = train_stop + math.floor(rows * .15)
    result = []
    for name, start, stop in (("train", 0, train_stop), ("validation", train_stop, validation_stop), ("test", validation_stop, rows)):
        count = (stop - start - sequence_length) // stride + 1
        if count < 1 or count > max_windows:
            raise ValueError("field split must have 1..100000 complete windows")
        result.append([name, start, stop, sequence_length, stride, count])
    return result
