"""Approved split-delivery plan stays distinct from existing tooling."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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
    receipt = json.loads((ROOT / "deployment/docker/split-delivery-acceptance-20261113.json").read_text(encoding="utf-8"))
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
