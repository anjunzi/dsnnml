"""Four-node integration example, with an ANALYTICAL REFERENCE HTTP bridge.

Run from the repository root::

    python examples/altitude_coupling/reference_bridge_demo.py --output /tmp/altitude-reference.json

The eight-face bridge is not CFD and is not a validated engineering model. Its
explicit relation p = 100000 + 1000*m lets this example check transport, operators,
feedback, conservation, convergence and cost collection against a known answer.
No physical model is replaced with a ROM by this example.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dsnnml.coupling.high_fidelity import (  # noqa: E402
    PROTOCOL_VERSION, HighFidelityHTTPAdapter, HighFidelityRegistration,
)
from dsnnml.coupling.operator_adapter import OperatorAdapter  # noqa: E402
from dsnnml.coupling.solver_group import (  # noqa: E402
    ConservationRequirement, Evaluation, NodeSpec, PortSpec, SolverConfig,
    SolverGroup, VariableSpec,
)


FACE_COUNT = 8
FACE_IDS = ["reference-face-" + str(i) for i in range(FACE_COUNT)]
AREAS = [0.08, 0.12, 0.09, 0.11, 0.14, 0.16, 0.13, 0.17]
INLET_NORMALS = [[-1.0, 0.0, 0.0] for _ in FACE_IDS]
OUTLET_NORMALS = [[1.0, 0.0, 0.0] for _ in FACE_IDS]
FLUX_SHAPE = [0.8, 1.2, 0.9, 1.1, 1.3, 0.7, 1.4, 0.6]
DENSITY = [1.15, 1.20, 1.25, 1.30, 1.10, 1.18, 1.22, 1.28]
TOTAL_ENTHALPY = 300000.0
BASE_PRESSURE = 100000.0
PRESSURE_PER_FLOW = 1000.0
FEEDBACK_GAIN = 1e-5


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


MESH_SHA = digest({"face_ids": FACE_IDS, "areas_m2": AREAS,
                   "inlet_normals": INLET_NORMALS, "outlet_normals": OUTLET_NORMALS})
CASE_SHA = digest({"source_kind": "reference", "mesh_sha256": MESH_SHA,
                   "flux_shape": FLUX_SHAPE, "density_kg_m3": DENSITY,
                   "total_enthalpy_J_kg": TOTAL_ENTHALPY,
                   "bridge_equation": "p = 100000 + 1000*m",
                   "feedback_equation": "m = 2 + 1e-5*(p - 100000)"})


class AnalyticalReferenceBridge:
    """Small deterministic face-array bridge hosted on an ephemeral loopback port."""

    def __init__(self) -> None:
        self.inputs = {"mass_flux": PortSpec("kg/(m^2*s)", (FACE_COUNT,)),
                       "total_enthalpy": PortSpec("J/kg", (FACE_COUNT,))}
        self.outputs = {"density": PortSpec("kg/m^3", (FACE_COUNT,)),
                        "velocity": PortSpec("m/s", (FACE_COUNT, 3)),
                        "total_enthalpy": PortSpec("J/kg", (FACE_COUNT,)),
                        "static_pressure": PortSpec("Pa", (FACE_COUNT,))}
        self.identity = {"model_id": "eight-face-analytical-reference",
                         "model_version": "1", "solver_name": "analytical-reference-bridge",
                         "solver_version": "1", "case_sha256": CASE_SHA,
                         "mesh_sha256": MESH_SHA, "source_kind": "reference"}
        self.counts = {"health": 0, "capabilities": 0, "evaluate": 0, "quiesce": 0}
        self.completed = {}  # type: Dict[str, set]
        self.lock = threading.RLock()
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format_string, *args):
                pass

            def do_GET(self):
                self.dispatch()

            def do_POST(self):
                self.dispatch()

            def dispatch(self):
                operation = self.path.strip("/")
                if operation not in bridge.counts:
                    self.send_error(404)
                    return
                request = {}
                try:
                    if self.command == "POST":
                        size = int(self.headers.get("Content-Length", "0"))
                        if not 0 < size < 100000:
                            raise ValueError("bounded JSON request required")
                        request = json.loads(self.rfile.read(size))
                        if (request.get("schema_version") != PROTOCOL_VERSION
                                or request.get("request_id") != self.headers.get("X-DSNNML-Request-ID")
                                or any(request.get(key) != value for key, value in bridge.identity.items())):
                            raise ValueError("request identity differs")
                    with bridge.lock:
                        bridge.counts[operation] += 1
                        response = dict(bridge.identity, schema_version=PROTOCOL_VERSION,
                                        request_id=self.headers.get("X-DSNNML-Request-ID"))
                        if operation == "health":
                            response["status"] = "ready"
                        elif operation == "capabilities":
                            response.update(
                                state_mode="stateless", operations=["evaluate", "quiesce"],
                                quiesce_semantics="cancel_and_fence",
                                inputs={key: {"unit": value.unit, "shape": list(value.shape)}
                                        for key, value in bridge.inputs.items()},
                                outputs={key: {"unit": value.unit, "shape": list(value.shape)}
                                         for key, value in bridge.outputs.items()})
                        elif operation == "evaluate":
                            response.update(bridge.evaluate_reference(request))
                            bridge.completed.setdefault(request["session_id"], set()).add(request["evaluation_id"])
                        elif operation == "quiesce":
                            # Evaluation is synchronous under the same lock; no
                            # background numerical task survives this fence.
                            completed = bridge.completed.get(request["session_id"], set())
                            resolved = request["abort_evaluation_ids"]
                            response.update(session_id=request["session_id"],
                                            quiescent=all(item in completed for item in resolved),
                                            resolved_evaluation_ids=resolved)
                    content = json.dumps(response, allow_nan=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                except (ValueError, KeyError, TypeError):
                    self.send_error(422, "invalid reference bridge request")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def registration(self) -> HighFidelityRegistration:
        return HighFidelityRegistration(
            base_url="http://127.0.0.1:" + str(self.server.server_port),
            inputs=self.inputs, outputs=self.outputs, state_mode="stateless", **self.identity)

    def evaluate_reference(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Analytical formula only; this intentionally does not solve a PDE."""
        values = request["inputs"]
        flux = np.asarray(values["mass_flux"], dtype=float)
        h0 = np.asarray(values["total_enthalpy"], dtype=float)
        if (flux.shape != (FACE_COUNT,) or h0.shape != (FACE_COUNT,)
                or not np.all(np.isfinite(flux)) or not np.all(np.isfinite(h0))
                or np.any(flux >= 0) or np.any(h0 <= 0)):
            raise ValueError("expected strictly inward prescribed flux and positive total enthalpy")
        expected_units = {name: spec.unit for name, spec in self.inputs.items()}
        if (request["input_units"] != expected_units
                or request["input_sha256"] != digest({"inputs": values,
                                                       "input_units": expected_units,
                                                       "identity": self.identity})):
            raise ValueError("input contents differ")
        area = np.asarray(AREAS)
        density = np.asarray(DENSITY)
        incoming_flow = float(-np.dot(flux, area))
        incoming_energy = float(-np.dot(flux * h0, area))
        velocity = np.zeros((FACE_COUNT, 3))
        velocity[:, 0] = -flux / density
        outgoing_flux = density * velocity[:, 0]
        outgoing_flow = float(np.dot(outgoing_flux, area))
        outgoing_energy = float(np.dot(outgoing_flux * h0, area))
        pressure = BASE_PRESSURE + PRESSURE_PER_FLOW * incoming_flow
        mass_error = abs(outgoing_flow - incoming_flow)
        energy_error = abs(outgoing_energy - incoming_energy)
        mass_limit = 1e-10 + 1e-10 * abs(incoming_flow)
        energy_limit = 1e-6 + 1e-10 * abs(incoming_energy)
        return {
            "evaluation_id": request["evaluation_id"], "input_sha256": request["input_sha256"],
            "converged": True, "solver_exit_code": 0,
            "internal_residuals": {"reference_mass_balance_kg_s": mass_error,
                                   "reference_total_enthalpy_balance_W": energy_error},
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "outputs": {"density": density.tolist(), "velocity": velocity.tolist(),
                        "total_enthalpy": h0.tolist(), "static_pressure": [pressure] * FACE_COUNT},
            "output_units": {name: spec.unit for name, spec in self.outputs.items()},
            "diagnostics": {
                "source_kind": "reference", "equation": "p = 100000 + 1000*m",
                "conservation_residuals": {"mass": mass_error / mass_limit,
                                           "energy": energy_error / energy_limit},
                "conservation_residual_definition": "absolute_error / allowed_error; accept <= 1",
            },
        }


class ReferenceFeedback:
    """Low-dimensional analytical feedback, explicitly separate from a real engine."""

    def capabilities(self):
        return {"state_mode": "stateless", "source_kind": "reference"}

    def checkpoint(self):
        return None

    def restore(self, snapshot):
        return None

    def commit(self, evaluation_id):
        return None

    def evaluate(self, inputs, *, evaluation_id, timeout_seconds):
        flow = 2.0 + FEEDBACK_GAIN * (inputs["pressure"] - BASE_PRESSURE)
        return Evaluation(outputs={"target_mass_flow": flow}, converged=True,
                          output_units={"target_mass_flow": "kg/s"},
                          provenance={"source_kind": "reference", "evaluation_id": evaluation_id,
                                      "equation": "m = 2 + 1e-5*(p - 100000)",
                                      "engineering_validated": False})


def make_group(adapter: HighFidelityHTTPAdapter) -> SolverGroup:
    geometry = {"mesh_id": "reference-mesh-" + MESH_SHA,
                "face_ids": FACE_IDS, "areas": AREAS}
    boundary_inputs = {"target_mass_flow": PortSpec("kg/s")}
    boundary_outputs = {"mass_flux": PortSpec("kg/(m^2*s)", (FACE_COUNT,)),
                        "total_enthalpy": PortSpec("J/kg", (FACE_COUNT,))}
    boundary = OperatorAdapter(
        "mass_flow_inlet", dict(geometry, normals=INLET_NORMALS, density=DENSITY,
                               flux_shape=FLUX_SHAPE, target_total_enthalpy=TOTAL_ENTHALPY),
        boundary_inputs, boundary_outputs,
        {"mass_flux": "mass_flux", "total_enthalpy": "total_enthalpy"})
    summary_inputs = dict(adapter.registration.outputs)
    summary_outputs = {"mass_flow": PortSpec("kg/s"), "total_enthalpy": PortSpec("J/kg"),
                       "pressure": PortSpec("Pa")}
    summary = OperatorAdapter(
        "surface_summary", dict(geometry, normals=OUTLET_NORMALS, normal_convention="outward",
                                backflow_policy="reject"), summary_inputs, summary_outputs,
        {"mass_flow": "mass_flow", "total_enthalpy": "mass_average_total_enthalpy",
         "pressure": "mass_average_static_pressure"})
    nodes = [
        NodeSpec("boundary", boundary, {"target_mass_flow": "target_mass_flow"},
                 {"mass_flux": "inlet_mass_flux", "total_enthalpy": "inlet_total_enthalpy"},
                 boundary_inputs, boundary_outputs),
        NodeSpec("reference_http", adapter,
                 {"mass_flux": "inlet_mass_flux", "total_enthalpy": "inlet_total_enthalpy"},
                 {"density": "field_density", "velocity": "field_velocity",
                  "total_enthalpy": "field_total_enthalpy", "static_pressure": "field_pressure"},
                 adapter.registration.inputs, adapter.registration.outputs),
        NodeSpec("summary", summary,
                 {"density": "field_density", "velocity": "field_velocity",
                  "total_enthalpy": "field_total_enthalpy", "static_pressure": "field_pressure"},
                 {"mass_flow": "section_mass_flow", "total_enthalpy": "section_total_enthalpy",
                  "pressure": "section_pressure"}, summary_inputs, summary_outputs),
        NodeSpec("feedback", ReferenceFeedback(), {"pressure": "section_pressure"},
                 {"target_mass_flow": "target_mass_flow"}, {"pressure": PortSpec("Pa")},
                 {"target_mass_flow": PortSpec("kg/s")}),
    ]
    variables = [
        VariableSpec("target_mass_flow", "kg/s", atol=1e-10, rtol=1e-10, scale=2),
        VariableSpec("inlet_mass_flux", "kg/(m^2*s)", (FACE_COUNT,), atol=1e-10, rtol=1e-10, scale=2),
        VariableSpec("inlet_total_enthalpy", "J/kg", (FACE_COUNT,), atol=1e-6, rtol=1e-10, scale=TOTAL_ENTHALPY),
        VariableSpec("field_density", "kg/m^3", (FACE_COUNT,), atol=1e-10, rtol=1e-10, scale=1),
        VariableSpec("field_velocity", "m/s", (FACE_COUNT, 3), atol=1e-10, rtol=1e-10, scale=2),
        VariableSpec("field_total_enthalpy", "J/kg", (FACE_COUNT,), atol=1e-6, rtol=1e-10, scale=TOTAL_ENTHALPY),
        VariableSpec("field_pressure", "Pa", (FACE_COUNT,), atol=1e-5, rtol=1e-10, scale=BASE_PRESSURE),
        VariableSpec("section_mass_flow", "kg/s", atol=1e-10, rtol=1e-10, scale=2),
        VariableSpec("section_total_enthalpy", "J/kg", atol=1e-6, rtol=1e-10, scale=TOTAL_ENTHALPY),
        VariableSpec("section_pressure", "Pa", atol=1e-5, rtol=1e-10, scale=BASE_PRESSURE),
    ]
    requirements = [ConservationRequirement(node, quantity, 1.0)
                    for node in ("boundary", "reference_http") for quantity in ("mass", "energy")]
    return SolverGroup(variables, nodes,
                       SolverConfig(method="aitken", omega=0.5, max_iterations=60,
                                    timeout_seconds=30, model_timeout_seconds=5), requirements)


def run_demo() -> Dict[str, Any]:
    bridge = AnalyticalReferenceBridge()
    bridge.start()
    adapter = HighFidelityHTTPAdapter(bridge.registration())
    try:
        started = time.monotonic()
        preflight = adapter.preflight()
        preflight_seconds = time.monotonic() - started
        group = make_group(adapter)
        # This is a solver initial guess. Each face field is overwritten by its
        # owning node before any downstream node consumes it in the first sweep.
        initial = {variable.name: np.zeros(variable.shape).tolist() for variable in group.variables}
        initial["target_mass_flow"] = 2.0
        result = group.solve(initial, run_id="reference-" + str(time.time_ns()))
        exact_flow = 2.0 / (1.0 - FEEDBACK_GAIN * PRESSURE_PER_FLOW)
        exact_pressure = BASE_PRESSURE + PRESSURE_PER_FLOW * exact_flow
        analytic_check = {"available": result.state is not None, "passed": False}
        if result.state is not None:
            flow_error = abs(result.state["section_mass_flow"] - exact_flow)
            pressure_error = abs(result.state["section_pressure"] - exact_pressure)
            enthalpy_error = abs(result.state["section_total_enthalpy"] - TOTAL_ENTHALPY)
            analytic_check.update(
                expected_mass_flow_kg_s=exact_flow, expected_pressure_Pa=exact_pressure,
                expected_total_enthalpy_J_kg=TOTAL_ENTHALPY,
                mass_flow_absolute_error_kg_s=flow_error,
                pressure_absolute_error_Pa=pressure_error,
                total_enthalpy_absolute_error_J_kg=enthalpy_error,
                passed=flow_error <= 1e-8 and pressure_error <= 1e-4 and enthalpy_error <= 1e-7)
        evaluation_count_matches = (bridge.counts["evaluate"] ==
                                    result.costs["reference_http"]["evaluation_count"])
        passed = (result.status == "converged" and result.committed
                  and analytic_check["passed"] and evaluation_count_matches)
        return {
            "schema_version": "1.0", "evidence_scope": "reference_integration_only",
            "source_kind": "reference", "real_cfd_connected": False,
            "engineering_validated": False, "rom_replacement": False,
            "description": "Eight-face analytical reference bridge; no CFD/PDE or calibrated engine computation.",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "passed": passed, "face_count": FACE_COUNT, "case_sha256": CASE_SHA,
            "mesh_sha256": MESH_SHA,
            "execution_order": ["mass_flow_inlet", "reference_http", "surface_summary", "reference_feedback"],
            "normal_conventions": {"inlet": "outward (-x); inward flux is negative",
                                   "outlet": "outward (+x); outgoing flux is positive"},
            "prescribed_inlet_fields": ["mass_flux", "total_enthalpy"],
            "reference_model_outputs": ["density", "velocity", "total_enthalpy", "static_pressure"],
            "preflight": preflight, "preflight_wall_seconds": preflight_seconds,
            "cost_scope": "SolverGroup costs include calls/operators/checkpoint/restore/commit; preflight is separate.",
            "actual_http_requests": dict(bridge.counts),
            "evaluation_count_matches_costs": evaluation_count_matches,
            "analytic_check": analytic_check, "solver_result": result.to_dict(),
            "real_connection_missing": ["actual solver bridge endpoint and credentials",
                                        "real mesh/case/physical properties/boundary identities",
                                        "real run results and independent engineering acceptance"],
        }
    finally:
        adapter.close()
        bridge.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write complete JSON evidence to this path; default stdout.")
    arguments = parser.parse_args()
    report = run_demo()
    content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(content, encoding="utf-8")
    else:
        sys.stdout.write(content)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
