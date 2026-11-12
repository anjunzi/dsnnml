"""Owned zero-initialized paired sessions; no takeover of existing sessions."""

import copy
import math
import sqlite3
import threading
import uuid

import numpy as np
import torch

from dsnnml.inference.engine import EngineConflictError, EngineError
from dsnnml.inference.transition import validate_transition_models
from dsnnml.inference.transition_snapshot import (
    decode_transition_snapshot,
    encode_transition_snapshot,
)
from dsnnml.inference.transition_store import TransitionStoreConflict, TransitionStoreError
from dsnnml.models.transition_layer import SmoothTransitionConfig, SmoothTransitionLayer


class StatefulTransition:
    """Both tracks advance on every accepted input, including window endpoints.

    Times only select blending weights: they do not integrate model dynamics or
    prove the training sampling interval. Caller must own the engine and must
    not reset/step these private sessions separately. Persistence is opt-in and
    restores only owned records, never arbitrary external snapshots or HTTP.
    """

    def __init__(self, engine, high, low, window, *, initial_state_policy,
                 checkpoint_store=None, transition_id=None):
        if (checkpoint_store is None) != (transition_id is None):
            raise EngineError("双轨持久存储和ID必须同时提供")
        if initial_state_policy != "zero":
            raise EngineError("有状态双轨必须显式声明zero初始状态，不继承已有会话")
        high, low, window = copy.deepcopy((high, low, window))
        validate_transition_models(engine, high, low, kind="stateful_step")
        if not isinstance(window, dict) or set(window) != {"t_start", "t_end", "smoothness"}:
            raise EngineError("无效平滑窗口")
        self._layer = SmoothTransitionLayer(SmoothTransitionConfig(**window))
        self._engine = engine
        self._lock = threading.Lock()
        self._next_step = 0
        self._last_time = None
        self._last_response = None
        self._closed = False
        self._store, self._identity, self._revision = checkpoint_store, transition_id, None
        self._unavailable = False
        self._references = dict(high=high, low=low, window=window, initial_state_policy="zero")
        self._high = engine.create_session(high["model_id"])
        try:
            self._low = engine.create_session(low["model_id"])
            if self._store is not None:
                self._save(engine.snapshot_paired_sessions(self._high, self._low), 0, None, None)
        except BaseException:
            engine.close_session(self._high.session_id)
            if hasattr(self, "_low"):
                engine.close_session(self._low.session_id)
            raise

    def _store_call(self, method, *args, **kwargs):
        try:
            return method(*args, **kwargs)
        except (TransitionStoreError, OSError, sqlite3.Error) as exc:
            # Even an ambiguous commit error fences the local controller. Restore
            # must re-read durable state before any further response or advance.
            self._unavailable = True
            error = EngineConflictError if isinstance(exc, TransitionStoreConflict) else EngineError
            raise error("双轨持久记录不可继续使用，须重新恢复并核验") from exc

    def _check_current(self):
        if self._unavailable:
            raise EngineConflictError("双轨控制器已失效，须重新恢复")
        if self._store is not None:
            self._store_call(self._store.assert_current, self._identity, self._revision)

    def _save(self, states, next_step, last_time, last_response):
        record = encode_transition_snapshot(self._engine, self._references, states,
            next_step=next_step, last_time=last_time, last_response=last_response)
        self._revision = self._store_call(self._store.save, self._identity, record,
                                         expected_revision=self._revision)

    @classmethod
    def restore(cls, engine, store, identity):
        """Claim a durable generation, fencing any earlier controller."""
        record = store.read(identity)
        if record["status"] != "active":
            raise EngineConflictError("双轨持久记录已关闭")
        decoded = decode_transition_snapshot(engine, record["payload"])
        self = cls.__new__(cls)
        self._engine, self._lock = engine, threading.Lock()
        self._references = decoded["references"]
        self._layer = SmoothTransitionLayer(SmoothTransitionConfig(**self._references["window"]))
        self._next_step, self._last_time = decoded["next_step"], decoded["last_time"]
        self._last_response = decoded["last_response"]
        self._closed, self._unavailable = False, False
        self._store, self._identity, self._revision = store, identity, record["revision"]
        self._high, self._low = engine.restore_paired_sessions(decoded["states"])
        try:
            self._revision = self._store_call(store.save, identity, record["payload"],
                                             expected_revision=record["revision"])
        except BaseException:
            self.detach()
            raise
        return self

    def step(self, inputs, *, time_value, expected_step, check_cancelled=None):
        """Replay only the latest identical committed request without advancing."""
        with self._lock:
            if self._closed:
                raise EngineError("双轨会话已关闭")
            self._check_current()
            if type(expected_step) is not int:
                raise EngineConflictError("双轨步号必须为整数")
            if type(time_value) not in (int, float) or not math.isfinite(time_value):
                raise EngineError("双轨时间必须有限且严格递增")
            try:
                prepared = np.array(inputs, dtype=np.float32, copy=True)
            except (TypeError, ValueError, OverflowError) as exc:
                raise EngineError("输入必须可表示为float32张量") from exc
            if prepared.ndim == 1:
                prepared = prepared.reshape(1, -1)
            if (prepared.ndim != 2 or prepared.shape != (1, len(self._references["high"]["input_names"]))
                    or not np.isfinite(prepared).all()):
                raise EngineError("双轨输入须为匹配模型维数的单行有限float32")
            key = (expected_step, time_value, prepared.tobytes())
            if self._last_response is not None and key == self._last_response[0]:
                if check_cancelled is not None:
                    check_cancelled()
                return copy.deepcopy(self._last_response[1])
            if expected_step != self._next_step:
                raise EngineConflictError("双轨步号或重放请求不匹配；不会再次推进")
            if self._next_step >= 2048:
                raise EngineError("双轨会话已达到2048步预算")
            if (type(time_value) not in (int, float) or not math.isfinite(time_value)
                    or self._last_time is not None and time_value <= self._last_time):
                raise EngineError("双轨时间必须有限且严格递增")
            weight = self._layer.weight(torch.tensor(time_value, dtype=torch.float64)).item()
            def persist(states, response):
                self._save(states, self._next_step + 1, time_value, (key, response))
            result = self._engine.paired_step_with_identity(self._high, self._low, prepared,
                high_weight=weight, check_cancelled=check_cancelled,
                before_commit=persist if self._store is not None else None)
            self._last_response = (key, result)
            self._next_step += 1
            self._last_time = time_value
            return copy.deepcopy(result)

    def close(self):
        with self._lock:
            if not self._closed:
                self._check_current()
                if self._store is not None:
                    self._store_call(self._store.close, self._identity, expected_revision=self._revision)
                self._release()

    def _release(self):
        self._engine.close_session(self._high.session_id)
        self._engine.close_session(self._low.session_id)
        self._last_response = None
        self._closed = True

    def detach(self):
        """Release this process's sessions without closing durable ownership."""
        with self._lock:
            if not self._closed:
                self._release()

    def info(self):
        with self._lock:
            if not self._closed:
                self._check_current()
            return dict(copy.deepcopy(self._references), next_step=self._next_step,
                        last_time=self._last_time, closed=self._closed)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class TransitionSessions:
    """Transport-neutral bounded registry; private engine session IDs never leave.

    Explicitly close pairs when finished. Registry shutdown permanently rejects
    new pairs and waits for each in-flight controller step before releasing it.
    Optional owned storage restores active records; no model approval or
    existing external session takeover is implied.
    """

    def __init__(self, engine, *, max_sessions=16, checkpoint_store=None):
        if type(max_sessions) is not int or not 1 <= max_sessions <= 16:
            raise ValueError("双轨会话容量必须为1到16的整数")
        self._engine = engine
        self._max_sessions = max_sessions
        self._pairs = {}
        self._lock = threading.Lock()
        self._closed = False
        self._store = checkpoint_store
        if checkpoint_store is not None:
            identities = checkpoint_store.active_ids()
            if len(identities) > max_sessions:
                raise EngineError("持久双轨记录超过会话容量")
            try:
                for identity in identities:
                    self._pairs[identity] = StatefulTransition.restore(engine, checkpoint_store, identity)
            except BaseException:
                self.shutdown()
                raise

    def create(self, high, low, window, *, initial_state_policy):
        with self._lock:
            if self._closed:
                raise EngineError("双轨登记已关闭")
            if len(self._pairs) >= self._max_sessions:
                raise EngineError("双轨会话容量已满，请先关闭不再使用的会话")
            identity = uuid.uuid4().hex
            controller = StatefulTransition(self._engine, high, low, window,
                initial_state_policy=initial_state_policy, checkpoint_store=self._store,
                transition_id=identity if self._store is not None else None)
            self._pairs[identity] = controller
            return dict(controller.info(), transition_id=identity)

    def _get(self, identity):
        if not isinstance(identity, str):
            raise EngineError("未知双轨会话")
        with self._lock:
            pair = self._pairs.get(identity)
            if pair is None:
                raise EngineError("未知双轨会话")
            return pair

    def get(self, identity):
        return dict(self._get(identity).info(), transition_id=identity)

    def step(self, identity, inputs, *, time_value, expected_step, check_cancelled=None):
        return self._get(identity).step(inputs, time_value=time_value, expected_step=expected_step,
                                        check_cancelled=check_cancelled)

    def close(self, identity):
        # Keep the slot occupied until both engine sessions have been released.
        with self._lock:
            pair = self._pairs.get(identity)
            if pair is None:
                raise EngineError("未知双轨会话")
            pair.close()
            del self._pairs[identity]

    def shutdown(self):
        with self._lock:
            self._closed = True
            for pair in self._pairs.values():
                pair.detach()
            self._pairs.clear()
