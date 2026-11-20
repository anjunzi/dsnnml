"""Real loopback transport tests using an explicitly labelled reference fixture.

The fixture is not CFD, does not represent a physical case and grants no real
high-dimensional-model or engineering-accuracy acceptance.
"""

import hashlib
import json
import os
import threading
import time
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dsnnml.coupling.high_fidelity import (
    PROTOCOL_VERSION,
    HighFidelityError,
    HighFidelityHTTPAdapter,
    HighFidelityRegistration,
    registration_report,
)
from dsnnml.coupling.solver_group import (
    ConservationRequirement, Evaluation, NodeSpec, PortSpec, SolverConfig,
    SolverGroup, VariableSpec,
)


CASE_SHA = hashlib.sha256(b"reference-case-only").hexdigest()
MESH_SHA = hashlib.sha256(b"reference-mesh-only").hexdigest()


class ReferenceModelHTTPFixture:
    def __init__(self, state_mode="stateless", source_kind="reference"):
        self.state_mode = state_mode
        self.source_kind = source_kind
        self.state = 0.0
        self.checkpoints = {}
        self.calls = []
        self.mode = "normal"
        self.auth = None
        self.supports_quiesce = False
        self.lock = threading.Lock()
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                self.handle_request()

            def do_POST(self):
                self.handle_request()

            def handle_request(self):
                request = {}
                if self.command == "POST":
                    request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                op = self.path.rsplit("/", 1)[-1]
                with fixture.lock:
                    fixture.calls.append((op, request))
                    fixture.auth = self.headers.get("Authorization")
                response = dict(fixture.identity(), schema_version=PROTOCOL_VERSION,
                                request_id=self.headers.get("X-DSNNML-Request-ID"))
                if op == "health":
                    response["status"] = "ready"
                elif op == "capabilities":
                    response.update({
                        "state_mode": fixture.state_mode,
                        "inputs": {"pressure": {"unit": "Pa", "shape": []}},
                        "outputs": {"mass_flow": {"unit": "kg/s", "shape": []}},
                        "operations": ["evaluate", "checkpoint", "restore", "commit"],
                        "restore_semantics": "quiescent_checkpoint",
                    })
                    if fixture.supports_quiesce:
                        response["operations"].append("quiesce")
                        response["quiesce_semantics"] = "cancel_and_fence"
                    if fixture.mode == "bad_capabilities":
                        response["state_mode"] = "unknown"
                    if fixture.mode == "capability_delay":
                        time.sleep(0.12)
                elif op == "checkpoint":
                    key = "checkpoint-" + str(len(fixture.checkpoints))
                    digest = hashlib.sha256(str(fixture.state).encode()).hexdigest()
                    fixture.checkpoints[key] = (fixture.state, digest)
                    response.update(checkpoint_id=key, state_sha256=digest, quiescent=True)
                elif op == "evaluate":
                    fixture.state += 1.0
                    response.update({
                        "evaluation_id": request["evaluation_id"],
                        "input_sha256": request["input_sha256"],
                        "outputs": {"mass_flow": request["inputs"]["pressure"] / 1000.0},
                        "output_units": {"mass_flow": "kg/s"},
                        "converged": True,
                        "solver_exit_code": 0,
                        "internal_residuals": {"continuity": 1e-9},
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                        "diagnostics": {"conservation_residuals": {"mass": 1e-10}},
                    })
                    modes = {
                        "stale_request": lambda: response.update(request_id="old-request"),
                        "wrong_model": lambda: response.update(model_version="changed-version"),
                        "wrong_mesh": lambda: response.update(mesh_sha256="0" * 64),
                        "wrong_evaluation": lambda: response.update(evaluation_id="previous-trial"),
                        "wrong_input": lambda: response.update(input_sha256="0" * 64),
                        "wrong_units": lambda: response.update(output_units={"mass_flow": "g/s"}),
                        "wrong_shape": lambda: response.update(outputs={"mass_flow": [1.0]}),
                        "nonfinite": lambda: response.update(outputs={"mass_flow": float("nan")}),
                        "nonconverged": lambda: response.update(converged=False),
                        "failed_solver": lambda: response.update(solver_exit_code=1),
                        "missing_residual": lambda: response.update(internal_residuals={}),
                        "stale_timestamp": lambda: response.update(completed_at="2000-01-01T00:00:00+00:00"),
                        "too_large": lambda: response.update(padding="x" * 4096),
                    }
                    if fixture.mode in modes:
                        modes[fixture.mode]()
                    if fixture.mode == "timeout":
                        time.sleep(0.12)
                elif op == "restore":
                    value, digest = fixture.checkpoints[request["checkpoint_id"]]
                    fixture.state = value
                    response.update(restored=True, quiescent=True,
                                    checkpoint_id=request["checkpoint_id"], state_sha256=digest)
                    if fixture.mode == "bad_restore":
                        response["state_sha256"] = "0" * 64
                    if fixture.mode == "active_restore":
                        response["quiescent"] = False
                elif op == "commit":
                    response.update(committed=True, evaluation_id=request["evaluation_id"])
                    if fixture.mode == "bad_commit":
                        response["committed"] = False
                elif op == "quiesce":
                    response.update(quiescent=True, session_id=request["session_id"],
                                    resolved_evaluation_ids=request["abort_evaluation_ids"])
                    if fixture.mode == "active_quiesce":
                        response["quiescent"] = False
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps(response).encode()
                if fixture.mode == "duplicate_json" and op == "evaluate":
                    body = body[:-1] + b', "converged": true}'
                if fixture.mode == "redirect" and op == "evaluate":
                    self.send_response(307)
                    self.send_header("Location", "/forbidden-redirect")
                else:
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def identity(self):
        return {"model_id": "test-reference", "model_version": "v1",
                "solver_name": "loopback-reference-fixture", "solver_version": "1",
                "case_sha256": CASE_SHA, "mesh_sha256": MESH_SHA,
                "source_kind": self.source_kind}

    def registration(self, **kwargs):
        values = dict(self.identity(), base_url="http://127.0.0.1:" + str(self.server.server_port),
                      inputs={"pressure": PortSpec("Pa")},
                      outputs={"mass_flow": PortSpec("kg/s")}, state_mode=self.state_mode)
        values.update(kwargs)
        return HighFidelityRegistration(**values)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class HighFidelityAdapterTests(unittest.TestCase):
    def setUp(self):
        self.fixture = ReferenceModelHTTPFixture()
        self.addCleanup(self.fixture.close)

    def adapter(self, **kwargs):
        adapter = HighFidelityHTTPAdapter(self.fixture.registration(**kwargs))
        self.addCleanup(adapter.close)
        return adapter

    def evaluate(self, adapter, evaluation_id="trial-1", timeout=2):
        return adapter.evaluate({"pressure": 12000.0}, evaluation_id=evaluation_id,
                                timeout_seconds=timeout)

    def test_reference_http_preflight_and_evaluate(self):
        adapter = self.adapter()
        preflight = adapter.preflight()
        self.assertEqual(preflight["status"], "protocol_verified")
        self.assertEqual(preflight["source_kind"], "reference")
        self.assertFalse(preflight["engineering_validated"])
        evaluation = self.evaluate(adapter)
        self.assertEqual(evaluation.outputs, {"mass_flow": 12.0})
        self.assertTrue(evaluation.converged)
        self.assertEqual(evaluation.output_units, {"mass_flow": "kg/s"})
        self.assertFalse(evaluation.provenance["engineering_validated"])
        self.assertGreaterEqual(evaluation.diagnostics["transport_wall_seconds"], 0)
        adapter.commit("trial-1")
        self.assertEqual(sum(op == "evaluate" for op, _ in self.fixture.calls), 1)

    def test_self_declared_real_solver_is_not_engineering_validation(self):
        self.fixture.source_kind = "real_solver"
        result = self.adapter(source_kind="real_solver").preflight()
        self.assertTrue(result["real_solver_declared"])
        self.assertFalse(result["engineering_validated"])
        self.assertFalse(result["actual_evaluation_observed"])

    def test_missing_registration_report_never_contacts_model(self):
        report = registration_report({"model_id": "unregistered", "case_sha256": "bad"})
        self.assertEqual(report["status"], "blocked")
        self.assertIn("base_url", report["missing_fields"])
        self.assertEqual(report["invalid_hashes"], ["case_sha256"])
        self.assertFalse(report["network_checked"])
        self.assertEqual(self.fixture.calls, [])

    def test_registration_rejects_embedded_credentials_and_unbounded_shapes(self):
        cfg = self.fixture.registration()
        invalid = [replace(cfg, base_url="http://user:password@localhost:9000"),
                   replace(cfg, base_url="http://localhost:9000?token=secret"),
                   replace(cfg, case_sha256="not-a-digest"),
                   replace(cfg, outputs={"mass_flow": PortSpec("kg/s", (4_000_001,))}),
                   replace(cfg, operation_timeout_seconds=float("inf"))]
        for registration in invalid:
            with self.subTest(registration=registration), self.assertRaises(HighFidelityError):
                HighFidelityHTTPAdapter(registration)

    def test_input_values_checked_before_network(self):
        adapter = self.adapter()
        for value in (True, [12000.0], float("nan"), "12000"):
            with self.subTest(value=value), self.assertRaises(HighFidelityError):
                adapter.evaluate({"pressure": value}, evaluation_id="unused",
                                 timeout_seconds=2)
        self.assertEqual(self.fixture.calls, [])

    def test_response_identity_field_checks(self):
        for mode in ("stale_request", "wrong_model", "wrong_mesh", "wrong_evaluation", "wrong_input"):
            with self.subTest(mode=mode):
                self.fixture.mode = mode
                adapter = self.adapter()
                with self.assertRaises(HighFidelityError) as result:
                    self.evaluate(adapter)
                self.assertEqual(result.exception.code, "MODEL_RESPONSE_IDENTITY_MISMATCH")

    def test_response_shape_unit_numeric_and_timestamp_checks(self):
        expectations = {"wrong_shape": "MODEL_PORT_INVALID", "wrong_units": "MODEL_PORT_INVALID",
                        "nonfinite": "MODEL_PROTOCOL_INVALID", "duplicate_json": "MODEL_PROTOCOL_INVALID",
                        "stale_timestamp": "MODEL_RESPONSE_STALE", "missing_residual": "MODEL_PROTOCOL_INVALID",
                        "failed_solver": "MODEL_SOLVER_FAILED"}
        for mode, code in expectations.items():
            with self.subTest(mode=mode):
                self.fixture.mode = mode
                adapter = self.adapter()
                with self.assertRaises(HighFidelityError) as result:
                    self.evaluate(adapter)
                self.assertEqual(result.exception.code, code)

    def test_internal_nonconvergence_cannot_commit(self):
        self.fixture.mode = "nonconverged"
        adapter = self.adapter()
        result = self.evaluate(adapter)
        self.assertFalse(result.converged)
        with self.assertRaises(HighFidelityError) as error:
            adapter.commit("trial-1")
        self.assertEqual(error.exception.code, "MODEL_COMMIT_INVALID")

    def test_replayed_evaluation_identity_does_not_execute_twice(self):
        adapter = self.adapter()
        self.evaluate(adapter)
        with self.assertRaises(HighFidelityError) as result:
            self.evaluate(adapter)
        self.assertEqual(result.exception.code, "MODEL_EVALUATION_ID_INVALID")
        self.assertEqual(sum(op == "evaluate" for op, _ in self.fixture.calls), 1)

    def test_redirect_is_rejected_without_following(self):
        self.fixture.mode = "redirect"
        with self.assertRaises(HighFidelityError) as result:
            self.evaluate(self.adapter())
        self.assertEqual(result.exception.code, "MODEL_HTTP_REJECTED")
        self.assertNotIn("forbidden-redirect", [op for op, _ in self.fixture.calls])

    def test_deadline_blocks_unsent_requests(self):
        adapter = self.adapter()
        adapter.set_deadline(time.monotonic() - 1)
        with self.assertRaises(HighFidelityError) as result:
            self.evaluate(adapter)
        self.assertEqual(result.exception.code, "MODEL_DEADLINE_EXCEEDED")
        self.assertEqual(self.fixture.calls, [])

    def test_evaluation_budget_includes_first_capability_request(self):
        adapter = self.adapter()
        self.fixture.mode = "capability_delay"
        with self.assertRaises(HighFidelityError) as result:
            self.evaluate(adapter, timeout=0.02)
        self.assertEqual(result.exception.code, "MODEL_TIMEOUT")
        self.assertNotIn("evaluate", [op for op, _ in self.fixture.calls])

    def test_stateless_timeout_without_quiescence_stays_unknown(self):
        adapter = self.adapter()
        checkpoint = adapter.checkpoint()
        self.fixture.mode = "timeout"
        with self.assertRaises(HighFidelityError) as result:
            self.evaluate(adapter, timeout=0.02)
        self.assertTrue(result.exception.state_unknown)
        with self.assertRaises(HighFidelityError) as restored:
            adapter.restore(checkpoint)
        self.assertEqual(restored.exception.code, "MODEL_QUIESCENCE_UNPROVEN")
        self.assertTrue(adapter.state_unknown)
        with self.assertRaises(HighFidelityError):
            self.evaluate(adapter, evaluation_id="no-blind-retry")
        self.assertEqual(sum(op == "evaluate" for op, _ in self.fixture.calls), 1)

    def test_stateless_timeout_needs_exact_cancellation_fence_acknowledgement(self):
        self.fixture.supports_quiesce = True
        adapter = self.adapter()
        checkpoint = adapter.checkpoint()
        self.fixture.mode = "timeout"
        with self.assertRaises(HighFidelityError):
            self.evaluate(adapter, timeout=0.02)
        self.fixture.mode = "active_quiesce"
        with self.assertRaises(HighFidelityError):
            adapter.restore(checkpoint)
        self.assertTrue(adapter.state_unknown)
        self.fixture.mode = "normal"
        adapter.restore(checkpoint)
        self.assertFalse(adapter.state_unknown)
        self.evaluate(adapter, evaluation_id="new-trial-after-proven-stop")

    def test_limited_response_bytes(self):
        adapter = self.adapter(max_response_bytes=2048)
        adapter.capabilities()
        self.fixture.mode = "too_large"
        with self.assertRaises(HighFidelityError) as result:
            self.evaluate(adapter)
        self.assertEqual(result.exception.code, "MODEL_RESPONSE_TOO_LARGE")

    def test_capability_mismatch(self):
        self.fixture.mode = "bad_capabilities"
        with self.assertRaises(HighFidelityError) as result:
            self.adapter().capabilities()
        self.assertEqual(result.exception.code, "MODEL_CAPABILITY_MISMATCH")

    def test_bearer_token_only_read_from_server_environment(self):
        name = "DSNNML_TEST_REFERENCE_TOKEN"
        original = os.environ.get(name)
        os.environ[name] = "test-only-credential"
        try:
            adapter = self.adapter(token_env=name)
            self.evaluate(adapter)
            self.assertEqual(self.fixture.auth, "Bearer test-only-credential")
            self.assertNotIn("test-only-credential", repr(adapter.registration))
        finally:
            if original is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = original

    def test_missing_credential_is_not_sent_or_retried(self):
        name = "DSNNML_TEST_NONEXISTENT_SECRET"
        original = os.environ.pop(name, None)
        try:
            with self.assertRaises(HighFidelityError) as result:
                self.evaluate(self.adapter(token_env=name))
            self.assertEqual(result.exception.code, "MODEL_AUTH_UNAVAILABLE")
            self.assertEqual(self.fixture.calls, [])
        finally:
            if original is not None:
                os.environ[name] = original


class StatefulHighFidelityAdapterTests(unittest.TestCase):
    def setUp(self):
        self.fixture = ReferenceModelHTTPFixture("checkpoint_restore")
        self.addCleanup(self.fixture.close)
        self.adapter = HighFidelityHTTPAdapter(self.fixture.registration())
        self.addCleanup(self.adapter.close)

    def evaluate(self, evaluation_id="trial-1", timeout=2):
        return self.adapter.evaluate({"pressure": 12000.0}, evaluation_id=evaluation_id,
                                     timeout_seconds=timeout)

    def test_checkpoint_restore_and_commit_actual_remote_state(self):
        checkpoint = self.adapter.checkpoint()
        self.evaluate()
        self.assertEqual(self.fixture.state, 1)
        self.adapter.restore(checkpoint)
        self.assertEqual(self.fixture.state, 0)
        self.evaluate("trial-2")
        self.adapter.commit("trial-2")
        self.assertEqual(self.fixture.state, 1)
        self.adapter.restore(checkpoint)
        self.assertEqual(self.fixture.state, 0)

    def test_timeout_not_retried_and_quiescent_restore_required(self):
        checkpoint = self.adapter.checkpoint()
        self.fixture.mode = "timeout"
        with self.assertRaises(HighFidelityError) as result:
            self.evaluate(timeout=0.02)
        self.assertEqual(result.exception.code, "MODEL_TIMEOUT")
        self.assertTrue(result.exception.state_unknown)
        self.assertTrue(self.adapter.state_unknown)
        with self.assertRaises(HighFidelityError):
            self.evaluate("trial-2")
        self.assertEqual(sum(op == "evaluate" for op, _ in self.fixture.calls), 1)
        self.fixture.mode = "active_restore"
        with self.assertRaises(HighFidelityError) as failed:
            self.adapter.restore(checkpoint)
        self.assertTrue(failed.exception.state_unknown)
        self.fixture.mode = "normal"
        self.adapter.restore(checkpoint)
        self.assertFalse(self.adapter.state_unknown)
        request = [request for op, request in self.fixture.calls if op == "restore"][-1]
        self.assertEqual(request["abort_evaluation_ids"], ["trial-1"])

    def test_wrong_restored_state_hash_is_not_accepted(self):
        checkpoint = self.adapter.checkpoint()
        self.evaluate()
        self.fixture.mode = "bad_restore"
        with self.assertRaises(HighFidelityError) as result:
            self.adapter.restore(checkpoint)
        self.assertEqual(result.exception.code, "MODEL_RESTORE_UNPROVEN")
        self.assertTrue(self.adapter.state_unknown)

    def test_commit_failure_requires_whole_group_restore(self):
        checkpoint = self.adapter.checkpoint()
        self.evaluate()
        self.fixture.mode = "bad_commit"
        with self.assertRaises(HighFidelityError) as result:
            self.adapter.commit("trial-1")
        self.assertTrue(result.exception.state_unknown)
        self.fixture.mode = "normal"
        self.adapter.restore(checkpoint)
        self.assertEqual(self.fixture.state, 0)
        self.assertFalse(self.adapter.state_unknown)

    def test_recovery_has_separate_bounded_budget_after_solve_deadline(self):
        checkpoint = self.adapter.checkpoint()
        self.evaluate()
        self.adapter.set_deadline(time.monotonic() - 1)
        self.adapter.restore(checkpoint)
        self.assertEqual(self.fixture.state, 0)

    def test_checkpoint_from_another_session_is_rejected(self):
        checkpoint = self.adapter.checkpoint()
        checkpoint["session_id"] = "another-session"
        with self.assertRaises(HighFidelityError) as result:
            self.adapter.restore(checkpoint)
        self.assertEqual(result.exception.code, "MODEL_CHECKPOINT_INVALID")

    def test_http_model_and_local_feedback_converge_as_one_solver_group(self):
        class ReferencePressureFeedback:
            def capabilities(self):
                return {"state_mode": "stateless"}

            def checkpoint(self):
                return None

            def restore(self, snapshot):
                pass

            def commit(self, evaluation_id):
                pass

            def evaluate(self, inputs, *, evaluation_id, timeout_seconds):
                return Evaluation(outputs={"pressure": 10000.0 + 100.0 * inputs["mass_flow"]},
                                  converged=True, output_units={"pressure": "Pa"},
                                  provenance={"source_kind": "reference"})

        variables = [VariableSpec("p", "Pa", atol=1e-6, rtol=0, scale=10000),
                     VariableSpec("m", "kg/s", atol=1e-9, rtol=0, scale=10)]
        nodes = [NodeSpec("reference_http", self.adapter, {"pressure": "p"}, {"mass_flow": "m"},
                          {"pressure": PortSpec("Pa")}, {"mass_flow": PortSpec("kg/s")}),
                 NodeSpec("feedback", ReferencePressureFeedback(), {"mass_flow": "m"},
                          {"pressure": "p"}, {"mass_flow": PortSpec("kg/s")},
                          {"pressure": PortSpec("Pa")})]
        result = SolverGroup(variables, nodes, SolverConfig(omega=1.0, max_iterations=30),
                             [ConservationRequirement("reference_http", "mass", 1e-8)]).solve(
                                 {"p": 10000.0, "m": 0.0})
        self.assertEqual(result.status, "converged", result.to_dict())
        self.assertTrue(result.committed)
        self.assertAlmostEqual(result.state["p"], 10000 / 0.9, places=6)
        self.assertAlmostEqual(result.state["m"], 10 / 0.9, places=8)
        self.assertEqual(self.fixture.state, 1.0)
        self.assertEqual(result.provenance["reference_http"]["source_kind"], "reference")
        self.assertEqual(result.costs["reference_http"]["evaluation_count"], result.iterations)
        self.assertGreater(result.costs["reference_http"]["restore_count"], 0)


if __name__ == "__main__":
    unittest.main()
