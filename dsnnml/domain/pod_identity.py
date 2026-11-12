"""POD configuration provenance, distinct from tensor/basis integrity checks."""

from dsnnml.domain.algorithm_definition import (
    resolve_algorithm_parameters,
    validate_algorithm_definition,
)

_UNSPECIFIED = object()


def resolve_field_pod_parameters(parameters):
    """A composed POD owns configuration only; data belongs to the field graph."""
    if "component_definition" in parameters and set(parameters) != {"component_definition"}:
        raise ValueError("derived field POD requires only component_definition")
    return resolve_algorithm_parameters("PODReducer", parameters)


def validate_pod_identity(pod, *, expected_definition=_UNSPECIFIED):
    """Return canonical identity; explicit None requires a preset POD.

    Inference can validate self-contained provenance. Candidate admission must
    additionally supply the definition from the frozen recipe/parent artifact.
    No digest here authenticates tensors; pinned artifact hashes remain required.
    """
    if not isinstance(pod, dict):
        raise ValueError("POD payload must be an object")
    definition = None
    if "component_definition" in pod:
        definition = validate_algorithm_definition(pod["component_definition"])
        if definition["base_component"] != "PODReducer":
            raise ValueError("POD provenance requires PODReducer definition")
        config = pod.get("config")
        actual = config.get("n_modes") if isinstance(config, dict) else None
        requested = definition["configuration"]["n_modes"]
        if type(actual) is not int or actual < 1 or (requested is not None and requested != actual):
            raise ValueError("POD definition differs from actual mode count")
    if expected_definition is not _UNSPECIFIED:
        expected = None if expected_definition is None else validate_algorithm_definition(expected_definition)
        if expected is not None and expected["base_component"] != "PODReducer":
            raise ValueError("expected POD identity requires PODReducer")
        if definition != expected:
            raise ValueError("POD definition differs from frozen recipe or parent")
    return definition
