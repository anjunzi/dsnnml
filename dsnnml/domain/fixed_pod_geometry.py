"""Tensor-free fixed-basis projection dimensions and existing rollout budgets."""


def projection_dimensions_valid(states, rank, inputs, outputs):
    return (all(type(v) is int for v in (states, rank, inputs, outputs))
            and 1 <= states <= 2048 and 1 <= rank <= min(states, 256)
            and 1 <= inputs <= 128 and 1 <= outputs <= 512)


def projection_rollout_cost(steps, states, rank, inputs, outputs):
    return dict(return_elements=(steps + 1) * (states + rank) + steps * outputs,
                multiply_adds=steps * (rank * rank + rank * inputs + outputs * rank + outputs * inputs)
                + (steps + 1) * states * rank)


def identification_fit_cost(steps, states, rank, inputs, outputs):
    rows = sum(steps)
    width = rank + inputs + 1
    return dict(rows=rows, width=width,
                input_elements=sum((count + 1) * states + count * (inputs + outputs) for count in steps),
                multiply_adds=rows * (states * rank + width * (width + rank + outputs)),
                basis_multiply_adds=states * rank * rank)


def identification_rollout_cost(steps, states, rank, inputs, outputs):
    # Keep the identification executor's existing estimate, not projection's.
    return dict(return_elements=(steps + 1) * (states + rank) + steps * outputs,
                multiply_adds=steps * (rank * rank + rank * inputs + outputs * (rank + inputs) + states * rank))
