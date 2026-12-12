"""Read-only P0-2 checks. Documentation consistency is not release approval."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEADS = ["README.md", "组件开发台账.md", "CODEX_RECONCILIATION.md", "dsnnml/service/README.md",
         "design/项目当前状态与交付基线.md", "design/未完成开发与待确认清单.md",
         "design/模型架构设计能力对照.md", "design/BASE-03b_安装交付一致性.md"]


def scope():
    return json.loads((ROOT / "design/当前版本验收范围.json").read_text(encoding="utf-8"))


def test_registered_candidate_retains_exact_prior_snapshot_reference():
    value = scope()
    # P0-2's immutability guard is explicitly retired at the reviewed transition.
    # The original bytes remain in the archive; CI checks its fixed identity.
    transition = value["candidate_transition"]
    assert transition["from"] == "close175-20261110"
    assert transition["to"] == value["current_candidate"]["id"]
    assert transition["previous_scope_snapshot"]["sha256"] == "ad099b96379d7993ba20976cf7b9b249b2214dd7295e81a01adc62c07204220a"
    assert value["historical_latest_matrix"]["windows_passed"] == 127
    matrix = value["latest_matrix"]
    assert matrix["windows_passed"] == 5554 and matrix["linux_passed"] == 5412
    assert matrix["windows_skipped"] == 22 and matrix["linux_skipped"] == 164
    assert not matrix["all_P0_complete"] and not matrix["all_groups_passed"]
    batches = value["candidate_batches"]
    assert len(batches) == 61 and sum(b["status"] == "passed" for b in batches) == 61
    assert len({b["previous_selection_id"] for b in batches if "previous_selection_id" in b}) == 58
    assert next(g for g in value["groups"] if g["id"] == "core")["status"] == "pending_review"
    followup = value["p0_execution_followup"]
    assert followup["shared_workspace_coordination"] == "completed"
    assert followup["status"] == "limited_execution_complete_core_pending_review"
    assert followup["current_candidate_id"] == value["current_candidate"]["id"]
    assert followup["historical_followup"]["sha256"] == transition["previous_scope_snapshot"]["sha256"]
    assert not followup["all_P0_complete"]
    assert followup["limited_domains_passed"] == 13
    previous_matrix = value["same_candidate_matrix_history"][0]
    assert previous_matrix["sha256"] == "67463b0bb51db980a7af0e0c9beab375c8a516f29cc7c3f025e6b722f1a7fbfb"
    assert previous_matrix["windows_passed"] == 3058
    assert value["same_candidate_matrix_history"][-1]["sha256"] == "673700fc262ebf5234cc666c190cf7513b20ed72e2cbd16c3da93d6bb315047c"
    p1 = value["p1_execution_followup"]
    assert p1["completed_domains"] == ["design", "cnn", "lstm", "field", "gnn", "temporal", "joint", "cnn_temporal", "anomaly", "sac", "reduction", "pod", "modal", "contracts", "analysis", "coupling", "docs"]
    assert p1["normal_win01_reruns"] == 0 and p1["reused_cnn_cases_per_platform"] == 166
    assert p1["cumulative_new_passed_by_platform"] == {"windows": 2496, "linux": 2492}
    assert len(p1["pending_domains"]) == 0
    assert p1["reused_lstm_cases_per_platform"] == 58
    assert p1["reused_field_cases_per_platform"] == 13
    assert p1["current_batch"]["new_passed_by_platform"] == {"windows": 341, "linux": 341}
    assert p1["current_batch"]["linux_platform_skipped"] == 0
    assert p1["current_batch"]["normal_win01_reruns"] == 0
    assert p1["current_batch"]["reused_cases_per_platform"] == 12
    document_batch = next(b for b in batches if b["id"] == "close192_docs")
    assert document_batch["verification_scope"] == "current_worktree_documentation"
    assert all(r["frozen_matrix_case_count_added"] == 0 for r in document_batch["evidence"])
    constructor_batch = next(b for b in batches if b["id"] == "close192_boundary_supplement_117")
    assert constructor_batch["selected_cpu_cases"] == 24
    assert constructor_batch["count_correction"]["previous_declared"] == 20
    anomaly = next(g for g in value["groups"] if g["id"] == "anomaly")
    extension = anomaly["scope_extension"]
    assert len(extension["original_tests"]) == 6
    assert extension["added_tests"] == ["tests/service/test_anomaly_candidate_api.py"]
    assert anomaly["tests"] == extension["original_tests"] + extension["added_tests"]
    storage = value["historical_storage_failure_followup"]
    assert storage["id"] == "CLOSE02-ENV01" and len(storage["original_failed_cases"]) == 3
    assert {r["platform"] for r in storage["current_receipts"]} == {"windows", "linux"}
    for group in (g for g in value["groups"] if g["id"] in p1["completed_domains"]):
        assert group["status"] == "passed" and group["execution_safety"] == "reviewed"
        assert {r["requirement_zh"] for r in group["requirement_evidence"]} == set(group["requirements_zh"])
        for requirement in group["requirement_evidence"]:
            assert requirement["source_evidence"] and requirement["test_files"]
            assert set(requirement["observations"]) == {"windows", "linux"}
            assert all(r["passed"] > 0 and r["receipts"] for r in requirement["observations"].values())
    assert all("须执行CLOSE175" not in b.get("candidate_note_zh", "") for b in batches)


def test_worktree_evidence_is_separate_and_linux_unknown_is_not_zero_passed():
    value = scope()
    status = value["worktree_status"]
    assert status["candidate_qualification"] is False
    assert status["next_candidate_built"] is True
    assert status["goal_status_observed"] == "cleared"
    assert status["next_steps"] == ["remaining_P1_scope_closeout", "win01_wait_actual_failure_evidence"]
    diagnostic = value["win01_diagnostic_followup"]
    assert diagnostic["user_authorized_limited_windows_trace"] is True
    assert diagnostic["status"] == "selected_trace_complete_fault_unreproduced"
    capture = diagnostic["capture_preflight_followup"]
    assert capture["elevation_succeeded"] is True
    assert capture["capture_scope_qualified"] is False
    assert capture["process_filter_qualified"] is False
    assert capture["file_events"] == 36 and capture["foreign_file_events"] == 21
    assert capture["stop_code"] == 0 and capture["worker_test_run"] is False
    assert capture["raw_evidence_private"] is True
    system_trace = diagnostic["system_trace_followup"]
    assert system_trace["authorized"] and system_trace["original_case_passed"]
    assert system_trace["limit_seconds"] == 15 and system_trace["max_bytes"] == 8388608
    assert system_trace["actual_seconds"] < system_trace["limit_seconds"]
    assert system_trace["circular_overwrite_confirmed"] is True
    assert system_trace["complete_startup_evidence"] is False
    assert system_trace["replacement_capture_executed"] is False
    assert system_trace["replacement_guard_unit_passed"] == 5
    sparse = diagnostic["sparse_trace_followup"]
    assert sparse["capture_executed"] is True
    assert sparse["selected_lifecycle_evidence_complete"] is True
    assert sparse["original_case_passed"] is True and sparse["root_cause_confirmed"] is False
    assert sparse["actual_seconds"] < 15 and sparse["etl_bytes"] < 8388608
    assert sparse["sequence_mode"] == "sequential" and sparse["process_identity_matches"]
    assert sparse["key_write_count"] == 3 and sparse["active_capture_sessions"] == []
    assert sparse["native_deadline_stop_verified"] is False
    assert diagnostic["original_timeout_seconds"] == 10
    assert diagnostic["acceptance_case_count_added"] == 0
    assert diagnostic["root_cause_confirmed"] is False
    assert diagnostic["active_capture_sessions"] == []
    candidate = status["repair_candidate"]
    assert candidate["id"] == value["current_candidate"]["id"]
    assert candidate["windows_passed"] == value["latest_matrix"]["windows_passed"]
    assert candidate["linux_passed"] == value["latest_matrix"]["linux_passed"]
    assert candidate["registered"] and not candidate["qualification_inherited"]
    assert not candidate["full_domain_qualification"]
    batches = {b["id"]: b for b in status["batches"]}
    assert set(batches) == {"CLOSE169", "CLOSE172", "CLOSE173"}
    assert batches["CLOSE169"]["linux_passed"] == 158
    for name in ("CLOSE172", "CLOSE173"):
        assert batches[name]["linux_passed"] is None
    for batch in batches.values():
        assert batch["included_in_current_candidate"] is True
        assert batch["evidence"]
        for record in batch["evidence"]:
            assert re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
            assert record["path"].startswith(".artifact-work/")
    # Local evidence availability is checked separately; CI need not own private artifacts.


def test_eight_historical_leads_preserve_same_frozen_summary_and_next_steps():
    paragraphs = []
    for relative in LEADS:
        content = (ROOT / relative).read_text(encoding="utf-8")
        if relative == "README.md":
            # The short current README deliberately links its historical text.
            # Keep verifying the original record, not resurrecting old next-steps.
            assert "项目说明与历史记录.md" in content
            content = (ROOT / "项目说明与历史记录.md").read_text(encoding="utf-8")
        summary = next(line for line in content.splitlines() if line.startswith("冻结包与工作区状态"))
        following = next(line for line in content.splitlines() if line.startswith("下一步：保留WIN01待审"))
        registered = next(line for line in content.splitlines() if line.startswith("已登记：CLOSE192"))
        for batch in scope()["worktree_status"]["batches"]:
            assert batch["id"] in summary
            assert str(batch["windows_passed"]) + "项" in summary
        assert "已清除持续目标" in following
        assert "SAFE-01" in following and "新代码不得继承旧候选通过数" in following
        assert "本候选实际结果已独立登记" in summary
        assert "61通过、0待执行" in registered
        assert "不代表14个P0域全通过" in summary
        assert "P0-1已完成" in summary and "P0-2只统一资料" in summary
        paragraphs.append((summary, following, registered))
    assert len(set(paragraphs)) == 1


def test_only_current_candidate_is_labelled_current_in_delivery_guide():
    text = (ROOT / "design/BASE-03b_安装交付一致性.md").read_text(encoding="utf-8")
    current = scope()["current_candidate"]
    names = re.findall(r"^### 当前冻结候选：(CLOSE\d+)", text, re.MULTILINE)
    assert names == [current["id"].split("-", 1)[0].upper()]
    lead = text.split("### 当前冻结候选：", 1)[1].split("### 历史冻结候选：", 1)[0]
    for field in ("source_sha256", "wheel_sha256", "receipt_sha256"):
        assert current[field] in lead
    assert scope()["latest_matrix"]["sha256"] in lead


def test_backlog_matches_open_findings_without_importing_historical_passes():
    text = (ROOT / "design/未完成开发与待确认清单.md").read_text(encoding="utf-8")
    rows = {parts[1].strip(): parts[2].strip() for line in text.splitlines()
            if line.startswith("| CLOSE") for parts in [line.split("|")]}
    for finding in scope()["open_findings"]:
        status = rows[finding["id"]]
        if finding["status"] == "fixed_pending_current_candidate_verification":
            assert "待" in status and "复验" in status
        elif finding["status"] == "fixed_verified_current_candidate":
            assert "CLOSE192限定复验已登记" == status
            assert finding["current_candidate_verification"]["candidate_identity"] == scope()["current_candidate"]
        elif finding["status"] == "fixed_pending_document_recheck":
            assert finding["id"] in {"CLOSE226-DOC01", "CLOSE192-DOC02"}
            assert "待独立复验" in status and finding["candidate_qualification"] is False
        elif finding["status"] == "fixed_verified_current_documentation":
            assert finding["id"] in {"CLOSE226-DOC01", "CLOSE192-DOC02"}
            assert "当前资料复验已登记" == status and finding["candidate_qualification"] is False
            assert finding["documentation_verification"]["frozen_failure_preserved"] is True
            assert set(finding["documentation_verification"]["platforms"]) == {"windows", "linux"}
        else:
            assert finding["status"] == "open" and "开放" in status
            assert finding["id"] == "CLOSE02-WIN01" and finding["candidate_qualification"] is False
    assert "原包" in text and "69项67通过2失败" in text
    assert "不授当前CLOSE35资格" not in text
    assert "| BASE-03 | CLOSE35已冻结" not in text
    assert "70份实际回执独立核验" not in text
    delivery = (ROOT / "design/最终交付清单与外部确认项.md").read_text(encoding="utf-8")
    for key in ("source_sha256", "wheel_sha256", "receipt_sha256"):
        assert scope()["current_candidate"][key] in delivery
    assert scope()["latest_matrix"]["sha256"] in delivery
    for term in ("CLOSE240", "资料包不是可安装软件包", "本地核验不是独立批准",
                 "WIN01", "含FMU离线包继续暂缓", "GRPC_ENABLE_FORK_SUPPORT=0",
                 "EXT-01", "EXT-02", "ENV-01", "ENV-02", "ENV-03", "DATA-01",
                 "API-01", "GATE-01", "UI-01", "RELEASE-01"):
        assert term in delivery
    feedback = json.loads(re.search(r"```json\s*(.*?)```", delivery, re.S).group(1))
    assert feedback["decision"] == "pending" and feedback["approved_scope"] == []
    assert feedback["approved_manifest_sha256"] is None
    assert "P0-1 | 工作区完成" in text and "P0-2 | 资料收敛完成" in text
    readme = (ROOT / "README.md").read_text(encoding="utf-8").split("## 历史阶段快讯", 1)[0]
    assert "当前候选原选批次已复验" not in readme


def test_component_ledger_explains_shared_fix_limits():
    text = (ROOT / "组件开发台账.md").read_text(encoding="utf-8")
    current = text.split("### 工作区公共修复覆盖", 1)[1].split("本表列出", 1)[0]
    for term in ("CLOSE169", "CLOSE172", "CLOSE173", "h/c批轴1", "静态batch=1",
                 "指标有效性", "旧卡不重写"):
        assert term in current
    guide = (ROOT / "design/耦合运算API对接指南.md").read_text(encoding="utf-8")
    examples = [json.loads(raw) for raw in re.findall(r"```json\s*(.*?)```", guide, re.S)]
    cases = json.loads((ROOT / "sample_data/coupling_api/cases.json").read_text(encoding="utf-8"))
    assert examples == [case["request"] for case in cases[:3]]
    for endpoint in ("conservation", "redistribute", "time-align"):
        assert 'curl -i -X POST "${BASE_URL}/coupling/' + endpoint + '"' in guide
    assert "recompute不自动重算" in guide
    api = (ROOT / "design/API接入总规范.md").read_text(encoding="utf-8")
    for term in ("执行、验收、下载、发布分别处理", "空规则不是默认达标", "失败Run的部分产物不公开下载",
                 "publishable只表达本次验收判断", "不应自动调用`retry`或`retrain`"):
        assert term in api
