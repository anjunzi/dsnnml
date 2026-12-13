"""SQLite control-plane repository for production orders and training runs.

SQLite is the local single-instance persistence baseline. Historical JSON indexes
are not imported; only current database records are authoritative.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import typing as _typing
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SCHEMA_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fingerprint(payload: _typing.Dict[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _json_dump(payload: _typing.Dict[str, Any]) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


class OrderConflictError(ValueError):
    """An immutable order id or idempotency key was reused inconsistently."""


class AuthorityChangedError(OrderConflictError):
    """The Run/order observed before admission no longer matches SQLite."""


class ReadOnlyRunRepository:
    """Child-process observations only: never initialize, migrate or write SQLite."""

    def __init__(self, db_path):
        self.db_path = Path(db_path).absolute()

    def get_run_with_order(self, job_id):
        if not isinstance(job_id, str) or _SAFE_ID.fullmatch(job_id) is None:
            return None
        # mode=ro (not immutable=1) observes live WAL commits from the owner.
        with closing(sqlite3.connect(self.db_path.as_uri() + "?mode=ro", uri=True, timeout=5)) as connection:
            connection.row_factory = sqlite3.Row
            return ProductionOrderRepository._run_with_order(connection, job_id)


class ProductionOrderRepository:
    """Persist orders and training runs in a local SQLite control plane."""

    def __init__(self, jobs_dir: _typing.Union[str, Path]):
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.jobs_dir / "control_plane.sqlite3"
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize_schema(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS production_orders (
                    order_id TEXT PRIMARY KEY,
                    order_json TEXT NOT NULL,
                    reserved_job_id TEXT NOT NULL,
                    request_fingerprint TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS ux_orders_idempotency_key
                    ON production_orders(idempotency_key)
                    WHERE idempotency_key <> '';

                CREATE TABLE IF NOT EXISTS training_runs (
                    job_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL DEFAULT '',
                    status_json TEXT NOT NULL,
                    submitted_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_runs_order_id
                    ON training_runs(order_id);
                """
            )
            connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")

    @staticmethod
    def request_fingerprint(
        order: _typing.Dict[str, Any],
        *,
        device: str,
        delivery_options: _typing.Dict[str, Any],
    ) -> str:
        from dsnnml.service.s3_production_inputs import source_order_identity

        immutable_order = source_order_identity(order) if "s3_input_binding" in order else dict(order)
        immutable_order.pop("order_id", None)
        return _fingerprint(
            {
                "order": immutable_order,
                "execution": {
                    "device": device,
                    "delivery_options": delivery_options,
                },
            }
        )

    @staticmethod
    def _valid_id(value: str) -> bool:
        return _SAFE_ID.fullmatch(value) is not None

    def has_submission(self, order_id, idempotency_key):
        """Read-only precheck; reserve() remains the atomic identity decision."""
        with closing(self._connect()) as connection:
            return connection.execute(
                "SELECT 1 FROM production_orders WHERE order_id = ? OR (idempotency_key <> '' AND idempotency_key = ?) LIMIT 1",
                (order_id, idempotency_key or ""),
            ).fetchone() is not None

    def reserve(
        self,
        *,
        order: _typing.Dict[str, Any],
        job_id: str,
        request_fingerprint: str,
        idempotency_key: _typing.Union[str, None],
        initial_run: _typing.Union[_typing.Dict[str, Any], None] = None,
        authority_observations: _typing.Union[_typing.Tuple[_typing.Dict[str, Any], ...], None] = None,
    ) -> _typing.Tuple[_typing.Dict[str, Any], bool]:
        """Reserve an order and optionally its pending run in one transaction.

        Internal observations are compared under the write transaction, including
        on replay. They are not client authorization tokens or file/model checks.
        Guarded admission requires an initial Run so both writes commit together.
        """
        order, initial_run, authority_observations = deepcopy((order, initial_run, authority_observations))
        if authority_observations is not None and (not authority_observations or initial_run is None):
            raise ValueError("guarded reservation requires observations and initial_run")
        order_id = str(order["order_id"])
        if not self._valid_id(order_id):
            raise ValueError("invalid order_id")
        if initial_run is not None and (
            initial_run.get("job_id") != job_id
            or initial_run.get("order_id") != order_id
            or initial_run.get("status") != "pending"
        ):
            raise ValueError("initial_run must be pending and match job_id/order_id")
        key = idempotency_key or ""
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            self._assert_authority(connection, authority_observations or ())
            if key:
                row = connection.execute(
                    "SELECT * FROM production_orders WHERE idempotency_key = ?",
                    (key,),
                ).fetchone()
                if row is not None:
                    if row["request_fingerprint"] != request_fingerprint:
                        raise OrderConflictError(
                            "idempotency_key was already used for a different request"
                        )
                    return self._order_record(connection, row, require_initial_run=authority_observations is not None), True

            row = connection.execute(
                "SELECT * FROM production_orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if row is not None:
                if row["request_fingerprint"] != request_fingerprint:
                    raise OrderConflictError(
                        f"production order is immutable and already exists: {order_id}"
                    )
                return self._order_record(connection, row, require_initial_run=authority_observations is not None), True

            now = _utc_now()
            try:
                connection.execute(
                    """
                    INSERT INTO production_orders (
                        order_id, order_json, reserved_job_id,
                        request_fingerprint, idempotency_key,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order_id,
                        _json_dump(order),
                        job_id,
                        request_fingerprint,
                        key,
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise OrderConflictError(
                    "order or idempotency key was reserved concurrently"
                ) from exc
            if initial_run is not None:
                if "tpe_selection_settlement" in initial_run:
                    raise ValueError("selection accounting belongs to the service owner")
                if any(field in initial_run for field in ("maintainer_launch", "linux_search_retry_claim", "ordinary_launch_authority", "ordinary_launch_required", "ordinary_retry_claim", "onnx_launch_authority", "restart_stop_unverified")):
                    raise ValueError("imported CNN launch journal belongs to the service owner")
                existing_run = connection.execute(
                    "SELECT 1 FROM training_runs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if existing_run is not None:
                    raise OrderConflictError(f"job_id already exists: {job_id}")
                from dsnnml.service.pod_dispatch_authority import pending_gate
                if "pod_dispatch_gate" in initial_run:
                    raise ValueError("POD dispatch gate must be registered by its owner")
                pod_gate = pending_gate(initial_run, order, self.jobs_dir)
                if pod_gate is not None:
                    initial_run["pod_dispatch_gate"] = pod_gate
                self._upsert_run(connection, initial_run)
            row = connection.execute(
                "SELECT * FROM production_orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            assert row is not None
            return self._order_record(connection, row), False

    def _assert_authority(self, connection, observations):
        """Compare detached observations within the caller's write transaction."""
        if not isinstance(observations, (tuple, list)):
            raise ValueError("authority observations must be a sequence")
        seen = set()
        for expected in observations:
            if (not isinstance(expected, dict) or set(expected) != {"run", "order"}
                    or not isinstance(expected["run"], dict) or not isinstance(expected["order"], dict)):
                raise ValueError("authority observation must contain a Run and its order")
            job_id = expected["run"].get("job_id")
            if not isinstance(job_id, str) or not self._valid_id(job_id) or job_id in seen:
                raise ValueError("authority observation identity is invalid or duplicated")
            seen.add(job_id)
            current = self._run_with_order(connection, job_id)
            if current is None or _json_dump(current) != _json_dump(expected):
                raise AuthorityChangedError("authoritative Run/order changed before reservation")

    def reserve_retry(self, *, source: _typing.Dict[str, Any], initial_run: _typing.Dict[str, Any],
                      authority_observations: _typing.Tuple[_typing.Dict[str, Any], ...] = (),
                      anomaly_recovery=None, control_recovery=None, pod_recovery=None,
                      ordinary_recovery=None, linux_search_recovery=None,
                      additional_authority_observations=()) -> _typing.Tuple[_typing.Dict[str, Any], bool]:
        """Atomically register a direct retry, without dispatch or file access.

        The caller must validate the model/data/checkpoint and supply freshly
        observed authority. Pending registration is not permission to execute.
        No source Run, order, or previous retry is overwritten on replay.
        Additional observations (for example a candidate's model parent) are
        checked in the same transaction but are not recovery-chain ancestors.
        """
        source, initial_run, authority_observations = deepcopy((source, initial_run, authority_observations))
        additional_authority_observations = deepcopy(tuple(additional_authority_observations))
        if (not isinstance(source, dict) or not isinstance(source.get("run"), dict)
                or not isinstance(source.get("order"), dict) or not isinstance(initial_run, dict)):
            raise ValueError("retry requires an authoritative source and pending Run")
        previous, order = source["run"], source["order"]
        if {"s3_publication", "s3_publication_required"}.intersection(previous):
            raise OrderConflictError("publication recovery requires its owning registration, never ordinary training retry")
        source_id, job_id = previous.get("job_id"), initial_run.get("job_id")
        order_id = order.get("order_id")
        if (any(not isinstance(value, str) or not self._valid_id(value) for value in (source_id, job_id, order_id))
                or source_id == job_id or previous.get("status") != "failed"
                or previous.get("order_id") != order_id or initial_run.get("order_id") != order_id
                or initial_run.get("source_job_id") != source_id or initial_run.get("status") != "pending"):
            raise ValueError("retry requires a different pending Run of the same failed source order")
        reason, key = initial_run.get("retry_reason"), initial_run.get("retry_idempotency_key")
        attempt = previous.get("attempt", 1)
        expected_fingerprint = _fingerprint({"source_job_id": source_id, "reason": reason})
        if (not isinstance(reason, str) or not isinstance(key, str) or type(attempt) is not int or attempt < 1
                or type(initial_run.get("attempt")) is not int or initial_run["attempt"] != attempt + 1
                or initial_run.get("root_job_id") != (previous.get("root_job_id") or source_id)
                or initial_run.get("retry_request_fingerprint") != expected_fingerprint
                or any(initial_run.get(field) != previous.get(field) for field in ("device", "delivery_options"))):
            raise ValueError("retry lineage, execution options or request identity differs")
        if key and job_id != "retry-" + hashlib.sha256(f"{source_id}\0{key}".encode()).hexdigest()[:20]:
            raise ValueError("retry job_id does not match its source-scoped idempotency key")
        if "anomaly_search_recovery" in initial_run or "anomaly_search_dispatch" in initial_run:
            raise ValueError("Transformer retry claim must be built from internal evidence")
        if "cnn_control_recovery" in initial_run or "cnn_control_dispatch_gate" in initial_run:
            raise ValueError("CNN control retry claim must be built from internal evidence")
        from dsnnml.service.pod_launch_authority import _component as pod_component
        from dsnnml.service.pod_retry_admission import registration_claim

        if any(field in initial_run for field in ("maintainer_launch", "linux_search_retry_claim", "ordinary_launch_authority", "ordinary_launch_required", "ordinary_retry_claim", "restart_stop_unverified", "onnx_launch_authority", "pod_retry_claim", "pod_launch_authority", "pod_dispatch_gate")):
            raise ValueError("POD retry cannot carry previous launch state or caller-supplied claims")
        if (pod_component(order) is not None) != (pod_recovery is not None):
            raise ValueError("POD retry requires stopped-source observations")
        if pod_recovery is not None:
            initial_run["pod_retry_claim"] = registration_claim([source, *authority_observations], initial_run, pod_recovery)
        from dsnnml.service import ordinary_process_authority as ordinary
        from dsnnml.service.s3_rbf_recovery import FIELD as RBF_FIELD
        from dsnnml.service.s3_rbf_recovery import applies as s3_rbf

        if (s3_rbf(order) or RBF_FIELD in initial_run) and ordinary_recovery is None:
            raise ValueError("RBF retry requires stopped-source and complete-stage observations")
        from dsnnml.service.s3_temporal_recovery import FIELD as TEMPORAL_FIELD
        from dsnnml.service.s3_temporal_recovery import TRAINING_FIELD
        from dsnnml.service.s3_temporal_recovery import applies as s3_temporal
        from dsnnml.service.temporal_pretraining_observation import FIELD as PRETRAINING_FIELD
        from dsnnml.service.temporal_pretraining_observation import registration_observation

        if PRETRAINING_FIELD in initial_run:
            raise ValueError("temporal pretraining claim must be built from internal observations")
        if ordinary_recovery is not None and "temporal_import_failure" in ordinary_recovery:
            from dsnnml.service.temporal_import_observation import (
                registration_observation as register_import,
            )

            if (TEMPORAL_FIELD in initial_run or TRAINING_FIELD in initial_run
                    or any(key in ordinary_recovery for key in ("temporal_pretraining", "temporal_pod_ready"))):
                raise ValueError("temporal import observation cannot mix phase or checkpoint claims")
            initial_run[PRETRAINING_FIELD] = register_import([source, *authority_observations],
                ordinary_recovery["temporal_import_failure"])
        if ordinary_recovery is not None and "temporal_pretraining" in ordinary_recovery:
            if TEMPORAL_FIELD in initial_run or TRAINING_FIELD in initial_run:
                raise ValueError("pretraining observation cannot carry POD/checkpoint claims")
            initial_run[PRETRAINING_FIELD] = registration_observation([source, *authority_observations], ordinary_recovery)
        if ordinary_recovery is not None and "temporal_pod_ready" in ordinary_recovery:
            from dsnnml.service.temporal_ready_observation import (
                registration_observation as register_ready,
            )

            if TEMPORAL_FIELD in initial_run or TRAINING_FIELD in initial_run or PRETRAINING_FIELD in initial_run:
                raise ValueError("completed POD phase cannot mix other phase or checkpoint claims")
            initial_run[PRETRAINING_FIELD] = register_ready([source, *authority_observations], ordinary_recovery["temporal_pod_ready"])
        if (s3_temporal(order) or TEMPORAL_FIELD in initial_run or TRAINING_FIELD in initial_run) and ordinary_recovery is None:
            raise ValueError("temporal retry requires stopped-source, POD and checkpoint observations")
        if ordinary_recovery is not None:
            if not ordinary.applies(order) or previous.get(ordinary.REQUIRED) is not True:
                raise ValueError("ordinary recovery requires enrolled source")
            initial_run[ordinary.CLAIM] = ordinary.registration_claim([source, *authority_observations], initial_run, ordinary_recovery)
        elif any(key in previous for key in (ordinary.FIELD, ordinary.REQUIRED)):
            raise ValueError("ordinary recovery requires stopped-source observations")
        tpe_contracts = {"cnn-tpe-order-v1", "cnn-seeded-tpe-order-v1", "cnn-multi-objective-tpe-order-v1"}
        tpe_retry = (previous.get("internal_execution_contract") in tpe_contracts
                     or initial_run.get("internal_execution_contract") in tpe_contracts)
        if tpe_retry and previous.get("internal_execution_contract") != initial_run.get("internal_execution_contract"):
            raise ValueError("TPE retry must retain its internal execution contract")
        if tpe_retry and any(field.startswith("tpe_") for field in initial_run):
            raise ValueError("TPE retry proposal cannot contain prior execution state or budget claims")
        if ("training_control" in order) != (control_recovery is not None):
            raise ValueError("CNN controlled retry requires recovery evidence")
        if control_recovery is not None:
            from dsnnml.service.cnn_control_retry_claim import recovery_claim

            if anomaly_recovery is not None:
                raise ValueError("mixed recovery claims are not supported")
            initial_run["cnn_control_recovery"] = recovery_claim(
                (source,) + tuple(authority_observations), initial_run, control_recovery)
            from dsnnml.service.cnn_control_dispatch_gate import pending_gate

            initial_run["cnn_control_dispatch_gate"] = pending_gate(initial_run["cnn_control_recovery"])
        if anomaly_recovery is not None:
            from dsnnml.service.anomaly_preview_budget import recovery_claim

            anomaly_recovery = deepcopy(anomaly_recovery)
            initial_run["anomaly_search_recovery"] = recovery_claim(source, initial_run, anomaly_recovery)
            initial_run["anomaly_search_dispatch"] = dict(schema_version="1.0", state="pending")
        if linux_search_recovery is not None:
            from dsnnml.service.linux_search_lineage import claim
            initial_run['linux_search_retry_claim'] = claim(source_id, job_id, linux_search_recovery['lineage_sha256'])
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            self._assert_authority(connection, (source,) + tuple(authority_observations)
                                   + additional_authority_observations)
            existing = self._run_with_order(connection, job_id)
            if existing is not None:
                identity = ("order_id", "source_job_id", "device", "delivery_options", "root_job_id", "attempt",
                            "retry_reason", "retry_idempotency_key", "retry_request_fingerprint",
                            "restart", "restart_request_fingerprint", "anomaly_search_recovery", "cnn_control_recovery",
                            "pod_retry_claim", "ordinary_retry_claim", "linux_search_retry_claim", "s3_pod_stage_claim", "s3_dmd_stage_claim", "s3_rom_stage_claim", "s3_projection_stage_claim", "s3_identification_stage_claim", "s3_rbf_stage_claim", "s3_temporal_pod_claim", "s3_temporal_checkpoint_claim", "s3_temporal_pretraining_claim")
                if tpe_retry:
                    identity += ("internal_execution_contract",)
                if (not key or _json_dump(existing["order"]) != _json_dump(order)
                        or any(_json_dump(existing["run"].get(field)) != _json_dump(initial_run.get(field))
                               for field in identity)):
                    raise OrderConflictError("retry job_id or idempotency key already belongs to another request")
                return existing["run"], True
            if tpe_retry:
                from dsnnml.service.tpe_retry_registration import require_unbranched_tpe_order

                require_unbranched_tpe_order(connection, source, initial_run)
            if linux_search_recovery is not None:
                from dsnnml.service.linux_search_lineage import require_tip
                require_tip(connection, (source,) + tuple(authority_observations))
            if control_recovery is not None:
                from dsnnml.service.cnn_control_retry_claim import require_unbranched_order

                require_unbranched_order(connection, (source,) + tuple(authority_observations))
            if anomaly_recovery is not None:
                from dsnnml.service.anomaly_preview_budget import claim_recovery_in_transaction

                claim_recovery_in_transaction(self, connection, initial_run["anomaly_search_recovery"],
                                              anomaly_recovery, (source,) + tuple(authority_observations))
            if pod_recovery is not None:
                from dsnnml.service.pod_dispatch_authority import pending_gate
                initial_run["pod_dispatch_gate"] = pending_gate(initial_run, order, self.jobs_dir)
            self._upsert_run(connection, initial_run)
            return initial_run, False

    def _order_record(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        require_initial_run: bool = False,
    ) -> _typing.Dict[str, Any]:
        if require_initial_run:
            initial = self._run_with_order(connection, row["reserved_job_id"])
            if initial is None or _json_dump(initial["order"]) != _json_dump(json.loads(row["order_json"])):
                raise OrderConflictError("guarded order reservation has no matching initial Run")
        run_rows = connection.execute(
            """
            SELECT job_id FROM training_runs
            WHERE order_id = ?
            ORDER BY julianday(submitted_at), rowid
            """,
            (row["order_id"],),
        ).fetchall()
        job_ids = [str(run["job_id"]) for run in run_rows]
        reserved_job_id = str(row["reserved_job_id"])
        if reserved_job_id and reserved_job_id not in job_ids:
            job_ids.append(reserved_job_id)
        return {
            "schema_version": "1.0",
            "order": json.loads(row["order_json"]),
            "job_ids": job_ids,
            "latest_job_id": job_ids[-1] if job_ids else reserved_job_id,
            "request_fingerprint": row["request_fingerprint"],
            "idempotency_key": row["idempotency_key"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get(self, order_id: str) -> _typing.Union[_typing.Dict[str, Any], None]:
        if not self._valid_id(order_id):
            return None
        with closing(self._connect()) as connection, connection:
            row = connection.execute(
                "SELECT * FROM production_orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            return self._order_record(connection, row) if row is not None else None

    def list(self) -> _typing.List[_typing.Dict[str, Any]]:
        with closing(self._connect()) as connection, connection:
            rows = connection.execute(
                "SELECT * FROM production_orders ORDER BY created_at DESC, order_id"
            ).fetchall()
            return [self._order_record(connection, row) for row in rows]

    def _upsert_run(
        self,
        connection: sqlite3.Connection,
        info: _typing.Dict[str, Any],
    ) -> None:
        job_id = str(info["job_id"])
        if not self._valid_id(job_id):
            raise ValueError("invalid job_id")
        from dsnnml.service.s3_publication_repository import protect_status_write

        info = protect_status_write(connection, info)
        now = _utc_now()
        connection.execute(
            """
            INSERT INTO training_runs (
                job_id, order_id, status_json, submitted_at, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                order_id = excluded.order_id,
                status_json = excluded.status_json,
                submitted_at = excluded.submitted_at,
                updated_at = excluded.updated_at
            """,
            (
                job_id,
                str(info.get("order_id") or ""),
                _json_dump(info),
                str(info.get("submitted_at") or now),
                now,
            ),
        )

    def upsert_run(self, info: _typing.Dict[str, Any]) -> None:
        with closing(self._connect()) as connection, connection:
            # Status writers must not erase an independently transacted root
            # preview budget with a stale in-memory Run snapshot.
            connection.execute("BEGIN IMMEDIATE")
            current = self._run_with_order(connection, info["job_id"])
            multi_contract = "cnn-multi-objective-tpe-order-v1"
            current_contract = current["run"].get("internal_execution_contract") if current else None
            if multi_contract in (current_contract, info.get("internal_execution_contract")):
                if current is None or current_contract != info.get("internal_execution_contract"):
                    raise OrderConflictError("multi-objective TPE contract requires immutable owner admission")
            # Only the owning budget transactions may introduce these fields. Ordinary
            # status writers can neither introduce nor erase/replace it.
            info = {key: value for key, value in info.items()
                    if key not in ("maintainer_launch", "linux_search_retry_claim", "ordinary_launch_authority", "ordinary_launch_required", "ordinary_retry_claim", "restart_stop_unverified", "onnx_launch_authority", "pod_launch_authority", "pod_retry_claim", "pod_dispatch_gate", "cnn_control_budget", "cnn_control_recovery", "cnn_control_dispatch_gate",
                                   "s3_pod_stage_claim", "s3_dmd_stage_claim", "s3_rom_stage_claim", "s3_projection_stage_claim", "s3_identification_stage_claim", "s3_rbf_stage_claim", "s3_temporal_pod_claim", "s3_temporal_checkpoint_claim", "s3_temporal_pretraining_claim",
                                   "tpe_recovery_reservation", "tpe_supervised_settlement", "tpe_delivery_reservation", "tpe_selection_settlement",
                                   "tpe_seed_recovery_reservation", "tpe_seed_supervised_settlement",
                                   "tpe_seed_delivery_reservation",
                                   "tpe_seed_delivery_recovery",
                                   "tpe_seed_export_settlement",
                                   "tpe_seed_publication",
                                   "tpe_seed_publication_settlement",
                                   "tpe_seed_completion",
                                   "tpe_seed_completion_verification",
                                   "tpe_seed_finalization",
                                   "tpe_seed_root_delivery",
                                   "tpe_seed_root_export_settlement",
                                   "tpe_seed_root_publication",
                                   "tpe_seed_root_publication_settlement",
                                   "tpe_seed_root_completion_verification",
                                   "tpe_seed_root_completion",
                                   "tpe_seed_root_finalization",
                                   "tpe_seed_root_finalization_settlement",
                                   "tpe_export_settlement", "tpe_publication", "tpe_publication_settlement", "tpe_delivery_recovery",
                                   "tpe_recovery_export_settlement", "tpe_preparation_settlement", "tpe_preparation_success",
                                   "tpe_completion", "tpe_finalization", "tpe_retry_preparation_success", "tpe_retry_preparation_settlement")}
            for field in ("maintainer_launch", "linux_search_retry_claim", "ordinary_launch_authority", "ordinary_launch_required", "ordinary_retry_claim", "restart_stop_unverified", "onnx_launch_authority", "pod_launch_authority", "pod_retry_claim", "pod_dispatch_gate", "transformer_search_preview_budget", "transformer_search_recovery_reservation",
                          "s3_pod_stage_claim", "s3_dmd_stage_claim", "s3_rom_stage_claim", "s3_projection_stage_claim", "s3_identification_stage_claim", "s3_rbf_stage_claim", "s3_temporal_pod_claim", "s3_temporal_checkpoint_claim", "s3_temporal_pretraining_claim",
                          "cnn_control_budget", "cnn_control_recovery", "cnn_control_dispatch_gate",
                          "tpe_recovery_reservation",
                          "tpe_supervised_settlement",
                          "tpe_selection_settlement",
                          "tpe_seed_recovery_reservation", "tpe_seed_supervised_settlement",
                          "tpe_seed_delivery_reservation",
                          "tpe_seed_delivery_recovery",
                          "tpe_seed_export_settlement",
                          "tpe_seed_publication",
                          "tpe_seed_publication_settlement",
                          "tpe_seed_completion",
                          "tpe_seed_completion_verification",
                          "tpe_seed_finalization",
                          "tpe_seed_root_delivery",
                          "tpe_seed_root_export_settlement",
                          "tpe_seed_root_publication",
                          "tpe_seed_root_publication_settlement",
                          "tpe_seed_root_completion_verification",
                          "tpe_seed_root_completion",
                          "tpe_seed_root_finalization",
                          "tpe_seed_root_finalization_settlement",
                          "tpe_delivery_reservation",
                          "tpe_export_settlement",
                          "tpe_publication",
                          "tpe_publication_settlement",
                          "tpe_delivery_recovery",
                          "tpe_recovery_export_settlement",
                          "tpe_preparation_settlement",
                          "tpe_preparation_success",
                          "tpe_completion",
                          "tpe_finalization",
                          "tpe_retry_preparation_success",
                          "tpe_retry_preparation_settlement",
                          "transformer_search_preview_gate",
                          "anomaly_search_recovery", "anomaly_search_recovery_settlement", "anomaly_search_dispatch"):
                if current is not None and field in current["run"]:
                    info = {**info, field: current["run"][field]}
            if (current is not None and any(field in current["run"] for field in
                    ("tpe_completion", "tpe_seed_completion", "tpe_seed_root_completion"))
                    and info != current["run"]):
                raise OrderConflictError("completed TPE Run is immutable")
            if (current is not None and "tpe_seed_root_finalization_settlement" in current["run"]
                    and info != current["run"]):
                raise OrderConflictError("owned root finalization settlement Run is immutable")
            if (info.get("internal_execution_contract") in {"cnn-tpe-order-v1", "cnn-multi-objective-tpe-order-v1"}
                    and info.get("status") == "succeeded"
                    and "tpe_completion" not in info):
                raise OrderConflictError("TPE success requires its owning completion transaction")
            if (info.get("internal_execution_contract") == "cnn-seeded-tpe-order-v1"
                    and info.get("status") == "succeeded"
                    and ("tpe_seed_root_completion" if info.get("attempt") == 1 else "tpe_seed_completion") not in info):
                raise OrderConflictError("TPE success requires its owning completion transaction")
            self._upsert_run(connection, info)

    def register_publication_intent(self, *, expected, intent, config):
        """Persist a validated local intent once; not publication/restore permission."""
        from dsnnml.service.s3_publication_repository import register_intent

        return register_intent(self, expected=expected, intent=intent, config=config)

    def publication_preparation(self, *, expected, intent, config):
        """Record the synchronous pre-intent owner and fixed draft; no upload."""
        from dsnnml.service.s3_publication_preparation import preparation

        return preparation(self, expected=expected, intent=intent, config=config)

    def confirm_publication_preparation_stopped(self, job_id):
        """Observe recorded preparer return/exit; not a recovery permission."""
        from dsnnml.service.s3_publication_preparation import confirm_stopped

        return confirm_stopped(self, job_id)

    def publication_execution(self, *, expected, config, store=None):
        """Own one synchronous publication invocation; separate from training return."""
        from dsnnml.service.s3_publication_execution import execution

        return execution(self, expected=expected, config=config, store=store)

    def settle_publication(self, *, expected, config, outcome, store=None, cancel_check=None):
        """Commit an owned publication result; no training or recovery grant."""
        from dsnnml.service.s3_publication_settlement import settle

        return settle(self, expected=expected, config=config, outcome=outcome, store=store, cancel_check=cancel_check)

    def reserve_publication_retry(self, *, source, job_id, config, store, idempotency_key="", reason="publication"):
        """Register only publication of original accepted files, never training."""
        from dsnnml.service.s3_publication_retry import reserve

        return reserve(self, source=source, job_id=job_id, config=config, store=store,
                       idempotency_key=idempotency_key, reason=reason)

    def confirm_publication_stopped(self, job_id):
        """Confirm recorded publication return/process exit, never grant recovery."""
        from dsnnml.service.s3_publication_execution import confirm_stopped

        return confirm_stopped(self, job_id)

    def publication_manifest(self, *, expected, config):
        """Build bounded remote-safe bytes from original committed object versions."""
        from dsnnml.service.s3_publication_receipts import prepare_manifest

        return prepare_manifest(self, expected=expected, config=config)

    def record_publication_object(self, *, expected, config, store, role, uri, cancel_check=None, execution=None):
        """Record a verified fixed object version; not publication success or recovery."""
        from dsnnml.service.s3_publication_receipts import record_object

        return record_object(self, expected=expected, config=config, store=store,
                             role=role, uri=uri, cancel_check=cancel_check, execution=execution)

    def get_run(self, job_id: str) -> _typing.Union[_typing.Dict[str, Any], None]:
        if not self._valid_id(job_id):
            return None
        with closing(self._connect()) as connection, connection:
            row = connection.execute(
                "SELECT status_json FROM training_runs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            return json.loads(row["status_json"]) if row is not None else None

    def get_run_with_order(self, job_id: str) -> _typing.Union[_typing.Dict[str, Any], None]:
        """Read Run and immutable order in one SQLite statement, without writes.

        This is an observation, not a reservation or a filesystem transaction.
        A missing order remains missing; never reconstruct it from order.json.
        """
        if not self._valid_id(job_id):
            return None
        with closing(self._connect()) as connection, connection:
            return self._run_with_order(connection, job_id)

    @staticmethod
    def _run_with_order(connection, job_id):
        row = connection.execute(
            "SELECT r.job_id, r.order_id, r.status_json, o.order_json "
            "FROM training_runs AS r LEFT JOIN production_orders AS o "
            "ON r.order_id = o.order_id WHERE r.job_id = ?", (job_id,),
        ).fetchone()
        if row is None:
            return None
        run = json.loads(row["status_json"])
        order = json.loads(row["order_json"]) if row["order_json"] is not None else None
        if (not isinstance(run, dict) or run.get("job_id") != row["job_id"]
                or run.get("order_id", "") != row["order_id"]
                or order is not None and (not isinstance(order, dict) or order.get("order_id") != row["order_id"])):
            raise ValueError("authoritative Run/order identity is inconsistent")
        return {"run": run, "order": order}

    def list_runs(self) -> _typing.List[_typing.Dict[str, Any]]:
        with closing(self._connect()) as connection, connection:
            rows = connection.execute(
                """
                SELECT status_json FROM training_runs
                ORDER BY julianday(submitted_at), job_id
                """
            ).fetchall()
            return [json.loads(row["status_json"]) for row in rows]
