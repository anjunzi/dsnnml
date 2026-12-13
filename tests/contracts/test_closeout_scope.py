"""Read-only closeout planning contracts, not candidate execution evidence."""

import json
from pathlib import Path

from dsnnml.domain.component_registry import component_catalog

ROOT = Path(__file__).resolve().parents[2]
SCOPE = ROOT / "design/当前版本验收范围.json"


def load_scope():
    return json.loads(SCOPE.read_text(encoding="utf-8"))


def test_scope_covers_current_components_and_required_capability_domains():
    scope = load_scope()
    groups = scope["groups"]
    ids = [group["id"] for group in groups]
    assert len(ids) == len(set(ids))
    assert set(ids) == {
        "core", "preflight", "design", "cnn", "lstm", "lstm_state", "field",
        "gnn", "temporal", "joint", "cnn_temporal", "anomaly", "sac",
        "reduction", "pod", "modal", "search", "tpe", "multi_tpe", "onnx",
        "inference", "maintenance", "contracts", "analysis", "coupling", "docs",
        "anomaly_search", "controller", "online", "analysis_api", "remote_gates",
    }
    # The November snapshot must not inherit evidence for later components.
    historical = {name for group in groups for name in group["components"]}
    additions = json.loads((ROOT / "design/交付增量验收范围.json").read_text("utf-8"))
    assert additions["baseline_id"] == scope["current_candidate"]["id"]
    assert additions["qualification_inherited"] is False
    extra = additions["components"]
    assert not historical.intersection(extra)
    assert historical.union(extra) == {item.component for item in component_catalog(status="production")}
    for entry in extra.values():
        assert entry["tests"] and all((ROOT / t).is_file() for t in entry["tests"])
        assert (ROOT / entry["example"]).is_file()
    assert scope["cross_cutting_requirements_zh"] and scope["completion_criteria_zh"]


def test_scope_uses_existing_explicit_tests_and_preserves_unverified_states():
    scope = load_scope()
    for group in scope["groups"]:
        assert group["status"] in scope["states"]
        assert group["priority"] in {"P0", "P1"}
        assert group["requirements_zh"] and group["tests"]
        assert len(group["tests"]) == len(set(group["tests"]))
        for relative in group["tests"]:
            path = ROOT / relative
            assert relative.startswith("tests/") and path.name.startswith("test_")
            assert path.suffix == ".py" and path.is_file()
            assert not path.is_symlink() and ROOT in path.resolve().parents
        if group["status"] == "passed":
            assert scope["current_candidate"] is not None
            assert group["execution_safety"] == "reviewed"
            assert group["evidence"]
            for record in group["evidence"]:
                assert set(scope["required_evidence_fields"]) <= record.keys()
                assert record["candidate_identity"] == scope["current_candidate"]
                assert record["exit_code"] == 0


def test_scope_never_treats_baseline_or_external_conditions_as_approval():
    scope = load_scope()
    assert scope["qualification_inherited"] is False
    policy = scope["execution_policy"]
    assert policy["python"] == "3.8"
    for name in ("existing_environments_only", "cpu_only", "no_install", "no_deploy",
                 "no_dependency_upgrade", "no_asset_delete", "no_commit_push", "no_fmu_release",
                 "review_fixtures_and_workers_before_execution",
                 "case_level_exclusions_must_be_explicit",
                 "never_restart_live_handle_for_observation_timeout"):
        assert policy[name] is True
    for row in scope["external_conditions"]:
        assert row["status"] == "external_condition"
    for row in scope["out_of_scope"]:
        assert row["status"] == "out_of_scope"


def test_candidate_transition_keeps_historical_evidence_separate():
    scope = load_scope()
    transition = scope["candidate_transition"]
    current = scope["current_candidate"]
    assert transition["to"] == current["id"]
    assert transition["from"] != current["id"]
    assert scope["historical_latest_matrix"]
    historical_count = 0
    for group in scope["groups"]:
        for record in group.get("historical_evidence", []):
            historical_count += 1
            assert record["candidate_identity"] != current
        for record in group.get("evidence", []):
            assert record["candidate_identity"] == current
        if group["status"] != "passed":
            # A reset status must not retain old affirmative qualification or
            # requirement-to-receipt mappings as the current conclusion.
            assert not group.get("qualification_zh"), group["id"]
            assert not group.get("requirement_evidence_zh"), group["id"]
            assert not group.get("requirement_evidence"), group["id"]
            assert group.get("selected_tests_status") != "passed", group["id"]
            for field in ("coverage_followup", "supplemental_selections"):
                assert not any(row.get("status") == "passed"
                               for row in group.get(field, [])), group["id"]
    assert historical_count > 0


def test_limited_candidate_batches_do_not_inherit_domain_qualification():
    scope = load_scope()
    batches = scope["candidate_batches"]
    assert len({batch["id"] for batch in batches}) == len(batches)
    for batch in batches:
        assert batch["status"] in scope["states"]
        assert batch["execution_safety"] == "reviewed"
        assert batch["selected_cpu_cases"] > 0
        assert len(batch["tests"]) == len(set(batch["tests"]))
        for relative in batch["tests"]:
            path = (ROOT / relative).resolve()
            assert relative.startswith("tests/") and path.is_file()
            assert ROOT in path.parents
        if batch["status"] == "passed":
            assert batch["evidence"]
            for record in batch["evidence"]:
                assert record["candidate_identity"] == scope["current_candidate"]
                assert record["exit_code"] == 0


def test_current_document_leads_match_scope_and_matrix():
    """Live summaries must not drift while historical receipts remain intact."""
    scope = load_scope()
    groups = scope["groups"]
    counts = {state: sum(g["status"] == state for g in groups) for state in scope["states"]}
    matrix = scope["latest_matrix"]
    candidate = scope["current_candidate"]["id"].split("-", 1)[0].upper()
    paths = ["项目说明与历史记录.md", "组件开发台账.md", "CODEX_RECONCILIATION.md", "dsnnml/service/README.md"]
    paths += ["design/" + name + ".md" for name in (
        "项目当前状态与交付基线", "未完成开发与待确认清单", "模型架构设计能力对照", "BASE-03b_安装交付一致性")]
    for relative in paths:
        lead = next(line for line in (ROOT / relative).read_text(encoding="utf-8").splitlines()
                    if line.startswith("当前进入已确认第二阶段：SAFE-01 Linux监督"))
        assert "以下数值仅属于冻结候选基线，不授新代码资格" in lead
        assert candidate + "候选已冻结" in lead, relative
        assert f"{len(groups)}能力域当前{counts['passed']}个限定CPU域通过、{counts['pending_execution']}待执行、{counts['pending_review']}待审" in lead, relative
        if counts['failed']:
            assert f"{counts['failed']}失败待修" in lead, relative
        assert f"Windows{matrix['windows_passed']}通过、Linux{matrix['linux_passed']}通过/{matrix['linux_skipped']}跳过" in lead, relative
    readme = (ROOT / "项目说明与历史记录.md").read_text(encoding="utf-8")
    active = readme.split("## 历史阶段快讯（非当前待办）", 1)[0]
    assert "冻结验收基线使用页首标明的" + candidate + "候选" in active
    assert "SAFE-01工作区增量另行验收" in active
    assert "固定双目标TPE已完成页首限定合同验收" not in active
