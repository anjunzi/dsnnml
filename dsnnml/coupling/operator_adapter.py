"""Trusted, finite operator allowlist for steady solver-group definitions."""
import copy

from .boundary_operators import reconstruct_mass_flow_inlet, reconstruct_pressure_outlet
from .solver_group import Evaluation
from .surface_operators import surface_average, surface_integral, surface_summary

OPERATIONS = {
    "surface_integral": surface_integral,
    "surface_average": surface_average,
    "surface_summary": surface_summary,
    "mass_flow_inlet": reconstruct_mass_flow_inlet,
    "pressure_outlet": reconstruct_pressure_outlet,
}
INPUT_UNITS = {
    "density": "kg/m^3", "velocity": "m/s", "total_enthalpy": "J/kg",
    "static_pressure": "Pa", "total_pressure": "Pa", "mass_flux": "kg/(m^2*s)",
    "target_mass_flow": "kg/s", "target_total_enthalpy": "J/kg",
    "flux_shape": "1", "enthalpy_profile": "J/kg", "tangential_velocity": "m/s",
    "backflow_total_enthalpy": "J/kg",
}
OUTPUT_UNITS = {
    "mass_flow": "kg/s", "forward_mass_flow": "kg/s", "reverse_mass_flow": "kg/s",
    "total_enthalpy_flow": "W", "mass_average_total_enthalpy": "J/kg",
    "mass_average_static_pressure": "Pa", "equivalent_total_pressure": "Pa",
    "mass_flux": "kg/(m^2*s)", "total_enthalpy": "J/kg", "static_pressure": "Pa",
    "backflow_total_enthalpy": "J/kg", "diagnostic_fields.velocity": "m/s",
    "diagnostic_fields.density": "kg/m^3", "diagnostic_fields.static_enthalpy": "J/kg",
}


class OperatorAdapter:
    def __init__(self, operation, configuration, input_specs, output_specs, output_fields):
        if operation not in OPERATIONS:
            raise ValueError("unknown coupling operator")
        if set(output_fields) != set(output_specs) or not output_fields:
            raise ValueError("every output needs an explicit result-field mapping")
        if set(configuration) & set(input_specs):
            raise ValueError("fixed operator configuration overlaps its dynamic inputs")
        self.operation = operation
        self.configuration = copy.deepcopy(configuration)
        self.input_specs, self.output_specs = dict(input_specs), dict(output_specs)
        self.output_fields = dict(output_fields)
        for name, spec in input_specs.items():
            expected = configuration.get("value_unit") if name == "values" else INPUT_UNITS.get(name)
            if expected is None or spec.unit != expected:
                raise ValueError("operator input unit or dynamic field is invalid: " + name)
        for name, field in output_fields.items():
            expected = OUTPUT_UNITS.get(field)
            if field == "value" and operation == "surface_average":
                expected = configuration.get("value_unit")
            if field == "value" and operation == "surface_integral":
                expected = "(%s)*m^2" % configuration.get("value_unit")
            if expected is None or output_specs[name].unit != expected:
                raise ValueError("operator output unit or field is invalid: " + name)

    def capabilities(self):
        return {"state_mode": "stateless", "source_kind": "operator"}

    def checkpoint(self):
        return None

    def restore(self, _snapshot):
        return None

    def commit(self, _evaluation_id):
        return None

    def evaluate(self, inputs, *, evaluation_id, timeout_seconds):
        if set(inputs) != set(self.input_specs):
            raise ValueError("operator input fields differ from registered ports")
        arguments = copy.deepcopy(self.configuration)
        arguments.update(inputs)
        result = OPERATIONS[self.operation](**arguments)
        if result.get("action") == "recompute" or result.get("status") == "undefined":
            raise ValueError("operator result is diagnostic-only: " + str(result.get("reasons", result.get("reason"))))
        outputs = {}
        for port, path in self.output_fields.items():
            value = result
            for part in path.split("."):
                value = value[part]
            if value is None:
                raise ValueError("required interface quantity is undefined: " + port)
            outputs[port] = value
        diagnostics = {"geometry_sha256": result["geometry_sha256"]}
        for key in ("equation_of_state_verified", "requires_solver_backflow_thermal_condition",
                    "prescribed_fields", "diagnostic_only_fields"):
            if key in result:
                diagnostics[key] = result[key]
        conservation = result.get("conservation")
        if conservation:
            if not conservation["passed"]:
                raise ValueError("boundary reconstruction failed conservation")
            diagnostics["boundary_conservation"] = conservation
            diagnostics["conservation_residuals"] = {
                "mass": conservation["mass"]["normalized_residual"],
                "energy": conservation["total_enthalpy_flow"]["normalized_residual"],
            }
            diagnostics["conservation_residual_definition"] = "absolute_error / allowed_error; accept <= 1"
        return Evaluation(outputs=outputs, converged=True,
                          output_units={key: spec.unit for key, spec in self.output_specs.items()},
                          diagnostics=diagnostics,
                          provenance={"source_kind": "operator", "operator": self.operation,
                                      "evaluation_id": evaluation_id,
                                      "mesh_id": result["mesh_id"]})
