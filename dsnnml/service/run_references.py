"""Bounded reverse declarations in one read-only control-plane snapshot."""

import json
import re
import sqlite3
import threading
import time
from collections import defaultdict, deque

FIELDS = frozenset({"source_job_id", "parent_job_id", "root_job_id", "resume_source_job_id",
                    "source_run_id", "root_run_id", "resume_source_run_id"})
STATES = frozenset({"pending", "running", "canceling", "succeeded", "failed", "canceled"})
MAX_ROWS = 1000  # Per table; orders without Runs must also be considered.
MAX_RECORD_BYTES = 1024 * 1024
MAX_BYTES = 8 * 1024 * 1024
MAX_VALUES = 50000
MAX_MATCHES = 256
MAX_SECONDS = 5
MAX_EDGES = 4096
MAX_CHAIN_DEPTH = 64
_SLOT = threading.BoundedSemaphore(1)


class ScanLimit(Exception):
    pass


def run_reference_report(job_id, db_path):
    result = {"schema_version": "1.1", "job_id": job_id, "status": "not_checked",
              "check_scope": "persisted_known_run_reference_graph", "references": [],
              "indirect_references": [], "target_status": "not_observed",
              "scanned_records": 0, "cleanup_allowed": False, "issues": [],
              "excluded_scopes": ["in_flight_uncommitted_records", "artifact_file_contents",
                                  "external_platform", "other_reference_fields", "live_readers_and_downloads",
                                  "dependencies_outside_known_graph"],
              "description_zh": "同一数据库快照内已知字段的直接/间接声明及状态；不核验停止证明，不是删除锁或恢复许可。"}
    if not _SLOT.acquire(blocking=False):
        result["issues"].append({"code": "REFERENCE_SCAN_BUSY", "description_zh": "引用盘点正在进行，请稍后重试。"})
        return result
    connection = None
    try:
        deadline = time.monotonic() + MAX_SECONDS
        remaining, values = MAX_BYTES, MAX_VALUES
        def check():
            if time.monotonic() >= deadline:
                raise ScanLimit()
        if db_path.resolve(strict=True) != db_path.absolute() or not db_path.is_file():
            raise ValueError("unsafe_database")
        connection = sqlite3.connect(db_path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.1)
        connection.execute("PRAGMA query_only=ON")
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        connection.execute("BEGIN")
        states, reserved, edges = {}, set(), []
        for table, key, column, kind, run_column in (("production_orders", "order_id", "order_json", "production_order", "reserved_job_id"),
                                         ("training_runs", "job_id", "status_json", "run", "job_id")):
            # Table/column identifiers above are constants, never user input.
            query = (f"SELECT substr({key}, 1, 129), length(CAST({column} AS BLOB)), "
                     f"CASE WHEN length(CAST({column} AS BLOB)) <= ? THEN {column} END, substr({run_column}, 1, 129) "
                     f"FROM {table} ORDER BY {key} LIMIT ?")
            for number, (owner, size, raw, owner_job) in enumerate(connection.execute(query, (MAX_RECORD_BYTES, MAX_ROWS + 1))):
                check()
                if any(not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", v)
                       for v in (owner, owner_job)):
                    raise ValueError("invalid_record_owner")
                if number >= MAX_ROWS or type(size) is not int or size > MAX_RECORD_BYTES:
                    raise ScanLimit()
                remaining -= size
                if remaining < 0:
                    raise ScanLimit()
                record = json.loads(raw)
                if not isinstance(record, dict) or record.get(key) != owner:
                    raise ValueError("invalid_record")
                if kind == "run":
                    state = record.get("status")
                    states[owner_job] = state if isinstance(state, str) and state in STATES else "unknown"
                else:
                    reserved.add(owner_job)
                stack = [(record, "", 0)]
                while stack:
                    check()
                    value, path, depth = stack.pop()
                    values -= 1
                    if depth > 32 or values < 0:
                        raise ScanLimit()
                    if isinstance(value, dict):
                        if len(value) + len(stack) > values:
                            raise ScanLimit()
                        for field, child in value.items():
                            pointer = path + "/" + field.replace("~", "~0").replace("/", "~1")
                            if len(pointer) > 2048:
                                raise ScanLimit()
                            if field in FIELDS:
                                if child is not None and not isinstance(child, str):
                                    raise ValueError("invalid_reference_field")
                                if child:
                                    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", child):
                                        raise ValueError("invalid_reference_id")
                                    if len(edges) >= MAX_EDGES:
                                        raise ScanLimit()
                                    edges.append((owner_job, child))
                                if child == job_id:
                                    if len(result["references"]) >= MAX_MATCHES:
                                        raise ScanLimit()
                                    result["references"].append({"owner_kind": kind, "owner_id": owner,
                                        "owner_job_id": owner_job, "owner_status": "not_observed",
                                        "field": field, "json_pointer": pointer, "target_job_id": job_id})
                            stack.append((child, pointer, depth + 1))
                    elif isinstance(value, list):
                        if len(value) + len(stack) > values:
                            raise ScanLimit()
                        stack.extend((child, path + "/" + str(index), depth + 1) for index, child in enumerate(value))
                result["scanned_records"] += 1
        for reference in result["references"]:
            reference["owner_status"] = states.get(reference["owner_job_id"], "reserved_without_run")
        result["target_status"] = states.get(job_id, "not_registered")
        reverse = defaultdict(set)
        for owner_job, dependency in edges:
            check()
            reverse[dependency].add(owner_job)
        queue, visited = deque([(job_id, [job_id])]), {job_id}
        while queue:
            check()
            current, chain = queue.popleft()
            for owner_job in sorted(reverse[current]):
                check()
                if owner_job in visited:
                    continue  # Self/duplicate/cyclic declarations do not expand forever.
                if len(chain) > MAX_CHAIN_DEPTH:
                    raise ScanLimit()
                visited.add(owner_job)
                path = [owner_job] + chain
                if len(chain) > 1:
                    if len(result["references"]) + len(result["indirect_references"]) >= MAX_MATCHES:
                        raise ScanLimit()
                    result["indirect_references"].append({"owner_job_id": owner_job,
                        "owner_status": states.get(owner_job, "reserved_without_run"),
                        "target_job_id": job_id, "distance": len(chain), "chain": path})
                queue.append((owner_job, path))
        if any(dependency not in states and dependency not in reserved for _, dependency in edges):
            result["status"] = "incomplete"
            result["issues"].append({"code": "REFERENCE_TARGET_UNRESOLVED",
                                     "description_zh": "已知引用含未登记目标，无法完整解释祖先链；已有结果仅为部分观察。"})
            return result
        check()
        result["status"] = "scanned"
    except ScanLimit:
        result["status"] = "incomplete"
        result["issues"].append({"code": "REFERENCE_SCAN_LIMIT", "description_zh": "达到时间、记录、字节、深度或结果上限；已有结果仅为部分结果。"})
    except (OSError, ValueError, TypeError, RecursionError, RuntimeError, sqlite3.Error):
        result["status"] = "incomplete"
        result["issues"].append({"code": "REFERENCE_SCAN_UNAVAILABLE", "description_zh": "数据库或记录无法安全读取，不能判定引用已全部检查。"})
    finally:
        if connection is not None:
            connection.close()
        _SLOT.release()
    return result
