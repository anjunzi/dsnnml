"""Approved split-delivery plan stays distinct from existing tooling."""

import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_release_audit_follows_links_from_their_delivered_locations(tmp_path):
    from scripts.audit_documentation import audit_release

    path = tmp_path / "release.zip"
    identity = {"release_version": "REL-test.1", "environment_version": "ENV-test.1"}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("release/release-manifest.json", json.dumps({"delivery_identity": identity}))
        z.writestr("release/README.md", "REL-test.1 ENV-test.1 [ok](source/design/a.md) [missing](../design/a.md)")
        z.writestr("release/source/deployment/docker/交付版本.txt", "REL-test.1 ENV-test.2")
        z.writestr("release/source/design/a.md", "text")
        z.writestr("release/source/sample_delivery/data/WORKFLOWS.md", "[doc](../design/a.md)")
    assert sorted(audit_release(path)) == [
        ("release/README.md", "../design/a.md"),
        ("release/source/deployment/docker/交付版本.txt", "environment_version"),
        ("release/source/sample_delivery/data/WORKFLOWS.md", "../design/a.md"),
    ]


def test_release_audit_checks_active_storage_pair_and_resnet_section(tmp_path):
    from scripts.audit_documentation import audit_release

    path = tmp_path / "wrong-guides.zip"
    identity = {"release_version": "REL-0.1.18-20261213.5", "environment_version": "ENV-test.3"}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("release/release-manifest.json", json.dumps({"delivery_identity": identity}))
        for name in ("README.md", "source/deployment/docker/交付版本.txt"):
            z.writestr("release/" + name, "REL-0.1.18-20261213.5 ENV-test.3")
        z.writestr("release/source/design/S3生产输入接入指南.md", "# 接入\n\n使用服务 20261213.4")
        z.writestr("release/source/design/API接入总规范.md",
                   "[示例](../benchmark/cifar100/README.md#http-训练与下载仅-linux-cpu-基准)")
        z.writestr("release/source/benchmark/cifar100/README.md", "## HTTP 训练与下载（Linux CPU 或单卡 CUDA）")
    assert {name for name, _ in audit_release(path)} == {
        "release/source/design/S3生产输入接入指南.md", "release/source/design/API接入总规范.md"}


def test_release_checks_current_report_and_role_rules_beyond_page_header(tmp_path):
    from scripts.audit_documentation import audit_release

    path = tmp_path / "stale-guides.zip"
    old = "交付核对-20261213.md"
    identity = {"release_version": "REL-0.1.18-20261214.1", "environment_version": "ENV-test.3"}
    guides = {
        "README.md": f"[核对单](deployment/docker/{old})",
        "deployment/docker/README.md": f"[核对单]({old})",
        "design/外部后端对接实施指南.md": "不是浏览器路径或对象存储URL。",
        "design/数据集与数据库对接规范.md": "HTTP/S3 URI 均不能直接作为算法输入。",
        "design/外部前端对接实施指南.md": "至少配置一个 `required=true` 的端到端指标，否则禁用下一步；",
    }
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("release/release-manifest.json", json.dumps({"delivery_identity": identity}))
        for name in ("README.md", "source/deployment/docker/交付版本.txt"):
            z.writestr("release/" + name, "REL-0.1.18-20261214.1 ENV-test.3")
        z.writestr("release/source/deployment/docker/" + old, "old")
        for name, rule in guides.items():
            z.writestr("release/source/" + name, "# 接入\n" + "\n" * 9 + rule)
    assert {name for name, _ in audit_release(path)} == {"release/source/" + name for name in guides}


def test_release_rejects_a_live_but_retired_report_and_old_backend_instructions(tmp_path):
    from scripts.audit_documentation import audit_release

    path = tmp_path / "wrong-version.zip"
    identity = {"release_version": "REL-0.1.18-20261214.1", "environment_version": "ENV-test.3"}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("release/release-manifest.json", json.dumps({"delivery_identity": identity}))
        for name in ("README.md", "source/deployment/docker/交付版本.txt"):
            z.writestr("release/" + name, "REL-0.1.18-20261214.1 ENV-test.3")
        z.writestr("release/source/deployment/docker/交付核对-20261213-5.md", "previous release")
        z.writestr("release/source/README.md", "[核对单](deployment/docker/交付核对-20261213-5.md)")
        z.writestr("release/source/deployment/docker/README.md", "[核对单](交付核对-20261213-5.md)")
        z.writestr("release/source/design/外部后端对接实施指南.md", "不是浏览器路径或对象存储URL。")
    assert {name for name, _ in audit_release(path)} == {
        "release/source/README.md", "release/source/deployment/docker/README.md",
        "release/source/design/外部后端对接实施指南.md",
    }


def test_release_cli_reports_only_documented_errata_for_exact_registered_bytes(tmp_path):
    # A standalone maintainer checkout; the ZIP must not supply its own exception.
    script = tmp_path / "scripts/audit_documentation.py"
    script.parent.mkdir()
    shutil.copyfile(ROOT / "scripts/audit_documentation.py", script)
    archive = tmp_path / "release.zip"
    identity = {"release_version": "REL-0.1.18-20261214.1", "environment_version": "ENV-test.3"}
    old = "交付核对-20261213-5.md"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("release/release-manifest.json", json.dumps({"delivery_identity": identity}))
        for name in ("README.md", "source/deployment/docker/交付版本.txt"):
            z.writestr("release/" + name, "REL-0.1.18-20261214.1 ENV-test.3")
        z.writestr("release/source/" + old, "previous receipt")
        z.writestr("release/source/README.md", f"[核对单]({old})")

    registry = tmp_path / "deployment/docker/DELIVERY_VERSIONS_20261214_1.json"
    registry.parent.mkdir(parents=True)
    release = dict(delivery_version=identity["release_version"], sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    registry.write_text(json.dumps({"release": release}), encoding="utf-8")
    doc = tmp_path / "design/交付与联调清单-20261214-1.md"
    doc.parent.mkdir()

    def check(expected):
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(script), "--release-zip", str(archive)],
                                capture_output=True, encoding="utf-8", timeout=30)
        assert result.returncode == expected, result.stderr
        return json.loads(result.stdout)

    assert check(1)["errors"]  # no erratum
    doc.write_text(f"| `release/source/README.md` | 不用 `{old}`，查包外核对单。 |", encoding="utf-8")
    report = check(0)
    assert not report["errors"] and report["warnings"][0][0] == "release/source/README.md"
    with zipfile.ZipFile(archive, "a") as z:
        z.writestr("release/extra.txt", "same version, different bytes")
    assert check(1)["errors"]


def test_current_pair_and_startup_do_not_point_to_retired_packages():
    folder = ROOT / "deployment/docker"
    info = (folder / "交付版本.txt").read_text(encoding="utf-8")
    quick = (folder / "QUICKSTART_OFFLINE.md").read_text(encoding="utf-8")
    pins = [line.split("：", 1)[1] for line in info.splitlines() if ".zip：" in line]
    assert len(pins) == 2 and pins[0].startswith("ENV-") and pins[1].startswith("REL-")
    for key in pins:
        assert key in info and key in quick
    for name in ("README.md", "deployment/docker/SPLIT_DELIVERY.md"):
        lead = (ROOT / name).read_text(encoding="utf-8").splitlines()[:8]
        assert "交付版本.txt" in "\n".join(lead)
    for guide in (quick, (ROOT / "design/MinIO训练与交付闭环.md").read_text(encoding="utf-8")):
        start = guide.index("up -d")
        assert "--wait" in guide[start:guide.index("/health", start)]


def test_split_delivery_plan_does_not_claim_unbuilt_packages_or_new_commands():
    guide = (ROOT / "deployment/docker/SPLIT_DELIVERY.md").read_text(encoding="utf-8")
    for text in ("start-offline.sh", "--pull=false --network=none", "--no-index --no-deps",
                 "--no-build --pull never", "环境镜像包", "算法代码资料包",
                 "GRPC_ENABLE_FORK_SUPPORT=0", "不依赖宿主Python", "不提供运行中任务跨容器续训资格",
                 "SPLIT-01", "SPLIT-02", "SPLIT-03", "SPLIT-04", "SPLIT-05"):
        assert text in guide, text
    old = (ROOT / "deployment/docker/OFFLINE_DELIVERY.md").read_text(encoding="utf-8")
    assert "完整服务镜像联合包" in old and "scripts.split_delivery" in old
    assert "scripts.offline_delivery split" not in guide


def test_readmes_are_short_and_preserve_history_separately():
    for relative, history in (("README.md", "项目说明与历史记录.md"),
                              ("deployment/docker/README.md", "历史部署记录.md")):
        path = ROOT / relative
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) < 100
        assert "SPLIT_DELIVERY.md" in text
        assert history in text and (path.parent / history).is_file()
        assert "已确认" in text


def test_offline_sample_example_uses_real_file_and_container_visible_uri():
    guide = (ROOT / "deployment/docker/SPLIT_DELIVERY.md").read_text(encoding="utf-8")
    sample = "minimal_lstm_blackbox/production_order.local.json"
    assert (ROOT / "sample_data" / sample).is_file()
    assert "--output-dir /data/samples-001" in guide
    assert "@/srv/dsnnml/data/samples-001/" + sample in guide
    assert "http://127.0.0.1:8080/production-orders/validate" in guide
    assert "仅预检请求不能当生产订单" in guide
    assert "旧联合交付工具" in guide


def test_operator_guide_pins_match_frozen_delivery_and_keep_safety_boundaries():
    guide = (ROOT / "deployment/docker/交付说明.md").read_text(encoding="utf-8")
    receipt = json.loads((ROOT / "deployment/docker/release-only-acceptance-20261114.json").read_text(encoding="utf-8"))
    for package in receipt["packages"].values():
        assert package["sha256"] in guide
        assert package["checksum_table_sha256"] in guide
    for required in ("DSNNML_PORT=18080", "--force-recreate", "port api 8080",
                     "停止新任务准入", "待恢复流程", "不自动修改宿主防火墙",
                     "submission_ready=true", "--network=none", "--no-build --pull never",
                     "-f release/compose.offline.gpu.yaml", "Python3.8", "目标机实跑",
                     "不改写封存ZIP", "不递归改权限", "不清空", "SHA校验失败",
                     "docker ps -a --filter label=com.docker.compose.project=dsnnml",
                     "有任何输出就暂停", "统一替换", "独立任务目录"):
        assert required in guide, required
    for path in (ROOT / "README.md", ROOT / "deployment/docker/README.md"):
        assert "交付说明.md" in path.read_text(encoding="utf-8")
    deploy = (ROOT / "deployment/docker/README.md").read_text(encoding="utf-8")
    assert "environment-images.tar" not in deploy
    assert "environment/images.tar" in deploy and "release/start-offline.sh" in deploy
    quick = (ROOT / "deployment/docker/QUICKSTART_OFFLINE.md").read_text(encoding="utf-8")
    assert "com.docker.compose.project=dsnnml" in quick
    assert "release/source/sample_data/WORKFLOWS.md" in quick


def test_external_versions_bind_existing_packages_without_claiming_repack():
    folder = ROOT / "deployment/docker"
    versions = json.loads((folder / "DELIVERY_VERSIONS.json").read_text(encoding="utf-8"))
    receipt = json.loads((folder / "release-only-acceptance-20261114.json").read_text(encoding="utf-8"))
    assert versions["label_kind"] == "release_embedded_version_environment_external_version"
    assert versions["production_approved"] is False
    for kind in ("environment", "release"):
        item = versions[kind]
        for field in ("sha256", "manifest_sha256", "checksum_table_sha256"):
            assert item[field] == receipt["packages"][kind][field]
        assert item["size_bytes"] == receipt["packages"][kind]["size"]
        assert item["delivery_version"] in (ROOT / "README.md").read_text(encoding="utf-8")
        assert item["delivery_version"] in (folder / "交付说明.md").read_text(encoding="utf-8")
    assert versions["release"]["source_commit"] == receipt["source_commit"]
    assert versions["release"]["requires_environment_version"] == versions["environment"]["delivery_version"]
    assert versions["release"]["requires_environment_manifest_sha256"] == versions["environment"]["manifest_sha256"]
    assert versions["previous_workspace_review"]["new_release_generated"] is False
    assert versions["current_delivery"]["new_release_generated"] is True
    assert versions["current_delivery"]["environment_retained_unchanged"] is True
    assert versions["reuse_policy"]["new_release_acceptance_required"] is True
    assert versions["reuse_policy"]["automatic_change_detection_gate_complete"] is True
    assert versions["reuse_policy"]["automatic_gate_scope"] == "declared_runtime_inputs_and_static_change_guard"
    assert versions["reuse_policy"]["arbitrary_dynamic_native_compatibility_proven"] is False
    assert versions["reuse_policy"]["release_only_runtime_rehearsal_complete"] is True


def test_reuse_documentation_contains_real_commands_and_no_implicit_repack():
    guide = (ROOT / "deployment/docker/SPLIT_DELIVERY.md").read_text(encoding="utf-8")
    for text in ("scripts.environment_reuse", "--baseline-release", "--catalog-sha256",
                 "--release-version", "--environment-version", "Requires-Dist", "退出码0",
                 "静态检查不能证明", "不代表该release已生成", "不回写旧包", "首批限定"):
        assert text in guide
    source = (ROOT / "scripts/split_delivery.py").read_text(encoding="utf-8")
    assert "check_reuse" in source and "verify_wheel_reuse" in source


def test_current_sample_and_plan_do_not_repeat_completed_delivery_todos():
    sample = (ROOT / "sample_data/README.md").read_text(encoding="utf-8")
    assert "两份式打包工具尚待实现" not in sample
    assert "DELIVERY_VERSIONS.json" in sample
    for name in ("算法服务演进计划", "未完成开发与待确认清单", "项目当前状态与交付基线"):
        text = (ROOT / "design" / (name + ".md")).read_text(encoding="utf-8")
        current = text.split("<details>", 1)[0]
        assert "2026-11-25" in current and "Python38受控回迁与清理记录.md" in current
        assert "R38-P0-1" in current and "当前推进计划-20261124.md" in current
        assert "WIN01" in current and "FMU" in current
        assert "封存" in current and "环境" in current
        assert "P1当前剩余：" not in current
