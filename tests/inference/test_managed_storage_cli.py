"""Independent inference CLI must not share an opt-in maintenance task store.

Fresh synthetic directories only. No training, Docker or artifact isolation.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def managed(tmp_path):
    jobs = tmp_path / "jobs"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.maintainer_supervisor", "init",
                             "--root", str(tmp_path / "control"), "--jobs", str(jobs), "--maintenance"],
                            cwd=str(ROOT), capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    return jobs


def invoke(*args):
    # subprocess.run kills and waits for this owned child on timeout. A live
    # listener is a test failure, never abandoned as an acceptance service.
    try:
        return subprocess.run([sys.executable, "-B", "-m", "scripts.serve_inference",
                               "--host", "127.0.0.1", "--port", "0", *map(str, args)],
                              cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", timeout=15,
                              env=dict(os.environ, PYTHONIOENCODING="utf-8", GRPC_ENABLE_FORK_SUPPORT="0"))
    except subprocess.TimeoutExpired as exc:
        output = exc.stderr or b""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        pytest.fail("Refusal did not terminate; owned child reaped. Observed: " + output)


def test_independent_cli_refuses_managed_registry_before_creation(managed):
    before = {p: p.read_bytes() for p in managed.rglob("*") if p.is_file()}
    target = managed / "inference-registry"
    result = invoke("--registry-dir", target)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "维护任务卷" in result.stderr
    assert "InferenceService 已启动" not in result.stdout + result.stderr
    assert not target.exists()
    assert {p: p.read_bytes() for p in managed.rglob("*") if p.is_file()} == before


def test_independent_cli_refuses_managed_model_before_registration(managed, tmp_path):
    from tests.inference.test_model_identity import model

    source = model(managed / "source.onnx", 3)
    before = source.read_bytes()
    destination = tmp_path / "independent-registry"
    result = invoke("--registry-dir", destination, "--model", "protected=" + str(source))
    assert result.returncode == 2, result.stdout + result.stderr
    assert "维护任务卷" in result.stderr
    assert "InferenceService 已启动" not in result.stdout + result.stderr
    assert source.read_bytes() == before and not destination.exists()


def test_independent_cli_refuses_managed_transition_store_before_database(managed, tmp_path):
    target = managed / "transitions"
    before = {p: p.read_bytes() for p in managed.rglob("*") if p.is_file()}
    result = invoke("--registry-dir", tmp_path / "independent-registry", "--transition-dir", target)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "维护任务卷" in result.stderr
    assert "InferenceService 已启动" not in result.stdout + result.stderr
    assert not target.exists()
    assert {p: p.read_bytes() for p in managed.rglob("*") if p.is_file()} == before


def test_existing_nonmaintenance_enrollment_keeps_prior_inference_behavior(tmp_path):
    from dsnnml.inference import inference_pb2 as pb
    from tests.inference.grpc_cli_support import running
    from tests.inference.test_model_identity import model

    jobs = tmp_path / "legacy-jobs"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.maintainer_supervisor", "init",
                             "--root", str(tmp_path / "legacy-control"), "--jobs", str(jobs)],
                            cwd=str(ROOT), capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    source = model(jobs / "source.onnx", 3)
    with running(tmp_path / "independent-registry", ("legacy", source)) as stub:
        result = stub.Predict(pb.PredictRequest(model_id="legacy", inputs=[0, 1], batch=2), timeout=5)
        assert list(result.outputs) == [3, 4]


def test_independent_delivered_copy_and_state_directories_remain_usable(managed, tmp_path):
    from dsnnml.inference import inference_pb2 as pb
    from tests.inference.grpc_cli_support import running
    from tests.inference.test_model_identity import model

    source = model(managed / "source.onnx", 5)
    delivered = tmp_path / "delivered.onnx"
    delivered.write_bytes(source.read_bytes())
    before = {p: p.read_bytes() for p in managed.rglob("*") if p.is_file()}
    with running(tmp_path / "independent-registry", ("delivered", delivered),
                 transition_dir=tmp_path / "independent-transitions") as stub:
        result = stub.Predict(pb.PredictRequest(model_id="delivered", inputs=[0, 1], batch=2), timeout=5)
        assert list(result.outputs) == [5, 6]
    assert {p: p.read_bytes() for p in managed.rglob("*") if p.is_file()} == before


@pytest.mark.skipif(sys.platform != "linux", reason="symlink fixture is validated on Linux")
@pytest.mark.parametrize("kind", ["model", "registry"])
def test_independent_cli_refuses_symlink_alias_into_managed_store(managed, tmp_path, kind):
    from tests.inference.test_model_identity import model

    alias = tmp_path / "alias"
    if kind == "model":
        source = model(managed / "source.onnx", 1)
        alias.symlink_to(source)
        args = ("--registry-dir", tmp_path / "independent", "--model", "alias=" + str(alias))
    else:
        alias.symlink_to(managed, target_is_directory=True)
        args = ("--registry-dir", alias / "registry")
    result = invoke(*args)
    assert result.returncode == 2 and "维护任务卷" in result.stderr
    assert "InferenceService 已启动" not in result.stdout + result.stderr


@pytest.mark.parametrize("fault", ["broken_json", "oversize", "unknown_contract", "duplicate_field", "missing_fields"])
def test_damaged_enrollment_never_becomes_unmanaged_access(managed, fault):
    marker = managed / ".maintainer-store.json"
    value = json.loads(marker.read_bytes())
    if fault == "broken_json":
        raw = b"{"
    elif fault == "oversize":
        raw = b" " * 4097
    elif fault == "duplicate_field":
        raw = b'{"contract":"maintainer-planned-store-v1","contract":"other"}'
    else:
        value.pop("maintenance_contract")
        if fault == "unknown_contract":
            value["contract"] = "unrecognized-version"
        else:
            value.pop("public_key_sha256")
        raw = json.dumps(value).encode()
    marker.write_bytes(raw)  # Only this test's fresh synthetic enrollment marker.
    target = managed / "registry"
    result = invoke("--registry-dir", target)
    assert result.returncode == 2 and "维护任务卷" in result.stderr
    assert marker.read_bytes() == raw and not target.exists()


def test_running_transition_fails_closed_when_storage_scope_becomes_unverifiable(tmp_path):
    import grpc

    from dsnnml.inference import inference_pb2 as pb
    from scripts.run_inference_switch_example import _model
    from tests.inference.grpc_cli_support import running

    high, low = tmp_path / "high.onnx", tmp_path / "low.onnx"
    _model(high, 1)
    _model(low, 10)
    transitions = tmp_path / "transitions"
    with running(tmp_path / "models", ("high", high), ("low", low), transition_dir=transitions) as stub:
        models = {item.model_id: item for item in stub.ListModels(pb.Empty(), timeout=5).models}

        def ref(name):
            return dict(model_id=name, model_sha256=models[name].model_sha256,
                        input_names=["x"], input_units=["1"], output_names=["y"], output_units=["1"])

        created = stub.CreateTransition(pb.CreateTransitionRequest(high=ref("high"), low=ref("low"),
            window=dict(t_start=0., t_end=1., smoothness="c1"), initial_state_policy="zero"), timeout=5)
        request = pb.TransitionStepRequest(transition_id=created.transition_id, inputs=[0.],
                                           expected_step=0, time_value=0.)
        database = transitions / "transitions.sqlite3"
        before = database.read_bytes()
        marker = transitions / ".maintainer-store.json"
        marker.write_bytes(b"{")  # New malformed test file, not a legitimate enrollment or stop proof.
        with pytest.raises(grpc.RpcError) as caught:
            stub.StepTransition(request, timeout=5)
        assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert "持久记录不可继续使用" in caught.value.details()
        marker.write_text(json.dumps(dict(contract="maintainer-planned-store-v1", store_id="a" * 32,
                                          public_key_sha256="b" * 64)), encoding="utf-8")
        # Making the test marker readable does not revive a failed controller.
        with pytest.raises(grpc.RpcError) as caught:
            stub.StepTransition(request, timeout=5)
        assert caught.value.code() == grpc.StatusCode.FAILED_PRECONDITION
        assert database.read_bytes() == before
