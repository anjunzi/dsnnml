"""Local-only coupling receipt, ownership and concurrency regression tests."""

import json
import pathlib
import tempfile
import threading
import unittest

from dsnnml.coupling.runtime import CouplingRuntime, CouplingRuntimeError
from dsnnml.coupling.solver_group import (
    Evaluation, NodeSpec, PortSpec, SolverConfig, SolverGroup, VariableSpec,
)


class LocalModel:
    """A synthetic stateful adapter, optionally paused at its first evaluation."""

    def __init__(self):
        self.state = 0
        self.calls = []
        self.capability_calls = 0
        self.closed = False
        self.calls_after_close = 0
        self.fail_capabilities = False
        self.fail_evaluate = False
        self.fail_restore = False
        self.source_kind = "reference"
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block_first = False
        self._guard = threading.Lock()
        self._inside = 0
        self.overlap = False

    def capabilities(self):
        self.capability_calls += 1
        if self.closed:
            self.calls_after_close += 1
            raise RuntimeError("model is closed")
        if self.fail_capabilities:
            raise RuntimeError("read-only capability check failed")
        return {"state_mode": "checkpoint_restore"}

    def checkpoint(self):
        return self.state

    def restore(self, snapshot):
        if self.fail_restore:
            raise RuntimeError("cannot establish restoration")
        self.state = snapshot

    def evaluate(self, inputs, *, evaluation_id, timeout_seconds):
        with self._guard:
            self._inside += 1
            self.overlap = self.overlap or self._inside > 1
            self.calls.append((inputs["input"], evaluation_id))
            index = len(self.calls)
        try:
            if self.closed:
                self.calls_after_close += 1
                raise RuntimeError("model was closed before execution")
            self.state += 1
            if self.block_first and index == 1:
                self.entered.set()
                if not self.release.wait(3):
                    raise RuntimeError("test release was not signalled")
            if self.fail_evaluate:
                raise RuntimeError("model calculation failed")
            return Evaluation(
                outputs={"out": inputs["input"]}, converged=True,
                output_units={"out": "1"},
                provenance={"source_kind": self.source_kind, "evidence_kind": "synthetic_test"},
            )
        finally:
            with self._guard:
                self._inside -= 1

    def commit(self, evaluation_id):
        return None

    def close(self):
        self.closed = True


def make_group(model):
    return SolverGroup(
        [VariableSpec("x", "1")],
        [NodeSpec("model", model, {"input": "x"}, {"out": "x"},
                  {"input": PortSpec("1")}, {"out": PortSpec("1")})],
        SolverConfig(omega=1.0, timeout_seconds=10, model_timeout_seconds=5),
    )


class TestCouplingRuntime(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = pathlib.Path(self.temporary.name)
        self.runtimes = []
        self.models = []

    def tearDown(self):
        # Always unblock fixtures before draining runtimes, including after a
        # failed assertion.  No background execution survives a test.
        for model in self.models:
            model.release.set()
        for runtime in reversed(self.runtimes):
            runtime.close()
        self.temporary.cleanup()

    def runtime(self, model=None, *, identity=None, max_pending=8):
        model = model or LocalModel()
        self.models.append(model)
        runtime = CouplingRuntime(
            {"altitude": make_group(model)}, evidence_dir=self.directory,
            registry_identity=identity or {"registry_version": "reference-test-1"},
            max_pending=max_pending,
        )
        self.runtimes.append(runtime)
        return runtime, model

    def test_same_key_replays_without_model_call_and_changed_input_conflicts(self):
        runtime, model = self.runtime()
        first = runtime.solve("altitude", {"x": 1}, "point-1")
        replay = runtime.solve("altitude", {"x": 1.0}, "point-1")
        self.assertEqual(first["status"], "converged")
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(first["run_id"], replay["run_id"])
        self.assertEqual(len(model.calls), 1)
        with self.assertRaises(CouplingRuntimeError):
            runtime.solve("altitude", {"x": 2}, "point-1")
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(runtime.get_result("altitude", "point-1")["result"]["state"], {"x": 1.0})

    def test_receipt_survives_restart_without_replay(self):
        first_runtime, first_model = self.runtime()
        original = first_runtime.solve("altitude", {"x": 3}, "persisted")
        first_runtime.close()
        second_runtime, second_model = self.runtime()
        replay = second_runtime.solve("altitude", {"x": 3}, "persisted")
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(replay["run_id"], original["run_id"])
        self.assertEqual(len(first_model.calls), 1)
        self.assertEqual(second_model.calls, [])

    def test_registry_identity_change_conflicts_with_old_key(self):
        first, _ = self.runtime(identity={"version": 1})
        first.solve("altitude", {"x": 1}, "same-key")
        first.close()
        second, model = self.runtime(identity={"version": 2})
        with self.assertRaises(CouplingRuntimeError):
            second.solve("altitude", {"x": 1}, "same-key")
        self.assertEqual(model.calls, [])

    def test_second_runtime_cannot_own_same_directory(self):
        self.runtime()
        with self.assertRaises(CouplingRuntimeError):
            CouplingRuntime({"altitude": make_group(LocalModel())}, evidence_dir=self.directory,
                            registry_identity={"registry_version": "reference-test-1"})

    def test_unknown_state_blocks_new_key_and_same_key_remains_readable(self):
        runtime, model = self.runtime()
        model.fail_evaluate = model.fail_restore = True
        unknown = runtime.solve("altitude", {"x": 1}, "uncertain")
        self.assertEqual(unknown["status"], "state_unknown")
        replay = runtime.solve("altitude", {"x": 1}, "uncertain")
        self.assertEqual(replay["status"], "state_unknown")
        self.assertTrue(replay["idempotent_replay"])
        model.fail_evaluate = model.fail_restore = False
        calls = len(model.calls)
        with self.assertRaises(CouplingRuntimeError):
            runtime.solve("altitude", {"x": 1}, "different-key")
        self.assertEqual(len(model.calls), calls)

    def test_unknown_receipt_survives_adapter_recreation(self):
        first, old_model = self.runtime()
        old_model.fail_evaluate = old_model.fail_restore = True
        self.assertEqual(first.solve("altitude", {"x": 1}, "unknown-old")["status"], "state_unknown")
        first.close()
        second, new_model = self.runtime()
        with self.assertRaises(CouplingRuntimeError):
            second.solve("altitude", {"x": 1}, "new-after-restart")
        self.assertEqual(new_model.calls, [])

    def test_interrupted_running_receipt_blocks_new_keys_after_restart(self):
        first, _ = self.runtime()
        record = first.solve("altitude", {"x": 1}, "interrupted")
        path = first._path("altitude", "interrupted")
        first.close()
        record.update(status="running", result=None)
        path.write_text(json.dumps(record), encoding="utf-8")
        second, model = self.runtime()
        self.assertEqual(second.get_result("altitude", "interrupted")["status"], "state_unknown")
        with self.assertRaises(CouplingRuntimeError):
            second.submit("altitude", {"x": 2}, "new-after-interruption")
        self.assertEqual(model.calls, [])

    def test_already_queued_work_stops_after_an_unknown_result(self):
        model = LocalModel()
        model.block_first = True
        model.fail_evaluate = model.fail_restore = True
        runtime, _ = self.runtime(model)
        runtime.submit("altitude", {"x": 1}, "will-be-unknown")
        self.assertTrue(model.entered.wait(1))
        runtime.submit("altitude", {"x": 2}, "queued-before-failure")
        model.release.set()
        runtime.close()
        self.assertEqual(len(model.calls), 1)
        queued = runtime.get_result("altitude", "queued-before-failure")
        self.assertNotIn(queued["status"], {"pending", "running", "converged"})

    def test_pending_response_mutation_cannot_change_executed_inputs(self):
        model = LocalModel()
        model.block_first = True
        runtime, _ = self.runtime(model)
        runtime.submit("altitude", {"x": 1}, "first")
        self.assertTrue(model.entered.wait(1))
        pending = runtime.submit("altitude", {"x": 2}, "second")
        pending["initial_state"]["x"] = 999.0
        model.release.set()
        runtime.close()
        final = runtime.get_result("altitude", "second")
        self.assertEqual(final["initial_state"], {"x": 2.0})
        self.assertEqual(final["result"]["state"], {"x": 2.0})
        self.assertEqual([entry[0] for entry in model.calls], [1.0, 2.0])

    def test_queue_bound_and_duplicate_pending_submission(self):
        model = LocalModel()
        model.block_first = True
        runtime, _ = self.runtime(model, max_pending=1)
        first = runtime.submit("altitude", {"x": 1}, "first")
        self.assertTrue(model.entered.wait(1))
        duplicate = runtime.submit("altitude", {"x": 1}, "first")
        self.assertTrue(duplicate["idempotent_replay"])
        self.assertEqual(duplicate["run_id"], first["run_id"])
        with self.assertRaises(CouplingRuntimeError):
            runtime.submit("altitude", {"x": 2}, "second")
        model.release.set()
        runtime.close()
        self.assertEqual(len(model.calls), 1)

    def test_async_and_sync_calls_are_serial(self):
        model = LocalModel()
        model.block_first = True
        runtime, _ = self.runtime(model)
        runtime.submit("altitude", {"x": 1}, "async")
        self.assertTrue(model.entered.wait(1))
        result, errors = [], []
        def synchronous():
            try:
                result.append(runtime.solve("altitude", {"x": 2}, "sync"))
            except BaseException as exc:
                errors.append(exc)
        thread = threading.Thread(target=synchronous)
        thread.start()
        model.release.set()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(result[0]["status"], "converged")
        self.assertFalse(model.overlap)
        self.assertEqual([entry[0] for entry in model.calls], [1, 2])

    def test_close_drains_reserved_synchronous_call_before_releasing_owner(self):
        runtime, model = self.runtime()
        entered = threading.Event()
        release = threading.Event()
        close_done = threading.Event()
        errors = []
        original = runtime._execute
        def before_execution(path, record):
            entered.set()
            if not release.wait(2):
                raise RuntimeError("test reservation release missing")
            return original(path, record)
        runtime._execute = before_execution
        def solve():
            try:
                runtime.solve("altitude", {"x": 1}, "reserved")
            except BaseException as exc:
                errors.append(exc)
        def close():
            try:
                runtime.close()
            finally:
                close_done.set()
        solve_thread = threading.Thread(target=solve)
        close_thread = threading.Thread(target=close)
        solve_thread.start()
        self.assertTrue(entered.wait(1))
        close_thread.start()
        try:
            self.assertFalse(close_done.wait(0.05), "close must wait for an already reserved solve")
        finally:
            release.set()
            solve_thread.join(2)
            close_thread.join(2)
        self.assertFalse(solve_thread.is_alive())
        self.assertFalse(close_thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(model.calls_after_close, 0)

    def test_preflight_rejects_closed_runtime(self):
        runtime, model = self.runtime()
        runtime.close()
        before = model.capability_calls
        with self.assertRaises(CouplingRuntimeError):
            runtime.preflight("altitude")
        self.assertEqual(model.capability_calls, before)

    def test_zero_evaluation_setup_cost_does_not_turn_clean_failure_unknown(self):
        runtime, model = self.runtime()
        model.fail_capabilities = True
        record = runtime.solve("altitude", {"x": 1}, "preflight-failure")
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["result"]["status"], "failed")
        self.assertTrue(record["result"]["restored"])
        self.assertEqual(model.calls, [])
        self.assertEqual(record["result"]["costs"]["model"]["evaluation_count"], 0)
        self.assertGreaterEqual(record["result"]["costs"]["model"]["capabilities_seconds"], 0)

    def test_cost_classification_cannot_invalidate_committed_state(self):
        runtime, model = self.runtime()
        model.source_kind = "unclassified_local_adapter"
        record = runtime.solve("altitude", {"x": 1}, "cost-classification")
        self.assertEqual(record["status"], "converged")
        self.assertEqual(record["result"]["status"], "converged")
        self.assertTrue(record["result"]["committed"])

    def test_structurally_corrupted_receipt_is_unreadable_and_never_replayed(self):
        runtime, model = self.runtime()
        runtime.solve("altitude", {"x": 1}, "broken")
        runtime._path("altitude", "broken").write_text("{}", encoding="utf-8")
        with self.assertRaises(CouplingRuntimeError):
            runtime.get_result("altitude", "broken")
        with self.assertRaises(CouplingRuntimeError):
            runtime.solve("altitude", {"x": 1}, "broken")
        self.assertEqual(len(model.calls), 1)

    def test_mixed_boolean_input_never_creates_a_receipt(self):
        runtime, model = self.runtime()
        with self.assertRaises(ValueError):
            runtime.solve("altitude", {"x": True}, "boolean")
        self.assertFalse(runtime._path("altitude", "boolean").exists())
        self.assertEqual(model.calls, [])


if __name__ == "__main__":
    unittest.main()
