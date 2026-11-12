"""Pure existing next-row window and centered-rank arithmetic."""

import math

MAX_TEMPORAL_BYTES = 64 * 1024 * 1024


def temporal_window_count(start, stop, sequence_length, stride=1):
    for name, value in (("start", start), ("stop", stop), ("sequence_length", sequence_length), ("stride", stride)):
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer")
    if start < 0 or sequence_length < 1 or stride < 1:
        raise ValueError("start must be nonnegative; sequence_length and stride must be positive")
    if stop - start <= sequence_length:
        raise ValueError("each split needs a history window and at least one next-row target")
    return (stop - start - sequence_length - 1) // stride + 1


def temporal_split_ranges(rows, train_fraction, validation_fraction):
    train_stop = math.floor(rows * train_fraction)
    validation_stop = train_stop + math.floor(rows * validation_fraction)
    return (("train", 0, train_stop), ("validation", train_stop, validation_stop), ("test", validation_stop, rows))


def temporal_rank_bound(train_rows, features):
    return min(train_rows - 1, features)
