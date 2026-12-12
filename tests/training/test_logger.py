# tests/training/test_logger.py
"""TrainingLogger JSONL 事件流单元测试"""

from __future__ import annotations

import json
import typing as _typing

import pytest

from dsnnml._paths import io_path
from dsnnml.training.logger import TrainingLogger


@pytest.mark.parametrize("root_length", [245, 280])
def test_long_path_log_preserves_identity_flush_and_append(tmp_path, root_length):
    root = tmp_path / ("x" * max(1, root_length - len(str(tmp_path)) - 1))
    path = root / "training-events-long-path.jsonl"
    assert len(str(path)) > 260
    with TrainingLogger(path, job_id="long-path", context={"stage_id": "stage-1"}) as log:
        assert log.path == path
        log.epoch({"epoch": 1, "note": "中文事件"})
        assert _read_events(io_path(path))[0]["note"] == "中文事件"
    with TrainingLogger(path, job_id="long-path", mode="a") as log:
        log.run_end(best_epoch=1, best_val_loss=0.5)
    events = _read_events(io_path(path))
    assert [event["event"] for event in events] == ["epoch", "run_end"]
    assert events[0]["stage_id"] == "stage-1"
    assert all(event["job_id"] == "long-path" for event in events)


def _read_events(path) -> _typing.List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class TestEventStream:
    def test_three_event_types_in_order(self, tmp_path):
        p = tmp_path / "job.jsonl"
        with TrainingLogger(p, job_id="J1", subject_id="S1") as log:
            log.run_start(epochs=3, lr=1e-3, device="cpu",
                          num_params=100, output_variables=["F", "SFC", "T4"])
            log.epoch({"epoch": 1, "train_loss": 0.5, "val_loss": 0.4, "val_r2": 0.9})
            log.epoch({"epoch": 2, "train_loss": 0.3, "val_loss": 0.25, "val_r2": 0.95})
            log.run_end(best_epoch=2, best_val_loss=0.25, stopped_early=False)

        events = _read_events(p)
        assert [e["event"] for e in events] == [
            "run_start", "epoch", "epoch", "run_end"
        ]

    def test_common_fields_present(self, tmp_path):
        p = tmp_path / "job.jsonl"
        with TrainingLogger(p, job_id="J42", subject_id="SUBJ") as log:
            log.run_start(epochs=1, lr=1e-3, device="cpu",
                          num_params=10, output_variables=["F"])
            log.run_end(best_epoch=0, best_val_loss=1.0)
        for e in _read_events(p):
            assert e["job_id"] == "J42"
            assert e["subject_id"] == "SUBJ"
            assert e["ts"].endswith("Z")

    def test_run_start_payload(self, tmp_path):
        p = tmp_path / "job.jsonl"
        with TrainingLogger(p) as log:
            log.run_start(epochs=50, lr=3e-4, device="cuda",
                          num_params=12345, output_variables=["F", "SFC", "T4"])
        e = _read_events(p)[0]
        assert e["epochs"] == 50
        assert e["lr"] == 3e-4
        assert e["device"] == "cuda"
        assert e["num_params"] == 12345
        assert e["output_variables"] == ["F", "SFC", "T4"]

    def test_epoch_record_passthrough(self, tmp_path):
        p = tmp_path / "job.jsonl"
        rec = {"epoch": 7, "train_loss": 0.1, "val_loss": 0.09,
               "val_r2": 0.99, "val_rmse": 12.3, "lr": 2e-4}
        with TrainingLogger(p) as log:
            log.epoch(rec)
        e = _read_events(p)[0]
        for k, v in rec.items():
            assert e[k] == v

    def test_run_end_has_duration(self, tmp_path):
        p = tmp_path / "job.jsonl"
        with TrainingLogger(p) as log:
            log.run_start(epochs=1, lr=1e-3, device="cpu",
                          num_params=1, output_variables=["F"])
            log.run_end(best_epoch=1, best_val_loss=0.5, stopped_early=True)
        end = _read_events(p)[-1]
        assert end["stopped_early"] is True
        assert end["best_epoch"] == 1
        assert end["duration_sec"] is not None
        assert end["duration_sec"] >= 0.0

    def test_flush_visible_before_close(self, tmp_path):
        # 每条立即 flush：未 close 也能被读到（后端实时 tail）
        p = tmp_path / "job.jsonl"
        log = TrainingLogger(p)
        log.run_start(epochs=1, lr=1e-3, device="cpu",
                      num_params=1, output_variables=["F"])
        assert len(_read_events(p)) == 1
        log.close()

    def test_each_line_is_valid_json(self, tmp_path):
        p = tmp_path / "job.jsonl"
        with TrainingLogger(p) as log:
            log.run_start(epochs=2, lr=1e-3, device="cpu",
                          num_params=1, output_variables=["F"])
            log.epoch({"epoch": 1})
            log.run_end(best_epoch=1, best_val_loss=0.1)
        with open(p, encoding="utf-8") as f:
            lines = [ln for ln in f if ln.strip()]
        assert len(lines) == 3
        for ln in lines:
            json.loads(ln)  # 不抛即合法
def test_stage_context_is_added_without_changing_event_names(tmp_path):
    p = tmp_path / "stage-context.jsonl"
    with TrainingLogger(
        p,
        context={
            "stage_id": "stage-2",
            "node_id": "network",
            "component": "LSTMBlackbox",
        },
    ) as log:
        log.run_start(
            epochs=1,
            lr=1e-3,
            device="cpu",
            num_params=1,
            output_variables=["F"],
        )
        log.run_end(best_epoch=1, best_val_loss=0.1)
    events = _read_events(p)
    assert [event["event"] for event in events] == ["run_start", "run_end"]
    assert all(event["stage_id"] == "stage-2" for event in events)
    assert all(event["node_id"] == "network" for event in events)


def test_explicit_stage_events(tmp_path):
    p = tmp_path / "stages.jsonl"
    with TrainingLogger(p) as log:
        log.stage_start("stage-1", "pod", "PODReducer")
        log.stage_end(
            "stage-1",
            "pod",
            "PODReducer",
            energy_captured=0.99,
        )
    events = _read_events(p)
    assert [event["event"] for event in events] == [
        "stage_start",
        "stage_end",
    ]
    assert events[-1]["energy_captured"] == 0.99
