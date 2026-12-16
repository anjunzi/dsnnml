"""Exercise the receiver's checklist against the delivered API and storage profile."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "design"
DOCKER = ROOT / "deployment/docker"


def read(path):
    return path.read_text(encoding="utf-8")


def checklist():
    revision = re.search(r"REL-[\d.]+-(\d{8})\.(\d+)", read(DOCKER / "交付版本.txt"))
    return read(DESIGN / ("交付与联调清单-{}-{}.md".format(*revision.groups())))


def test_storage_is_prepared_before_start_and_writer_can_confirm_ambiguous_uploads():
    guide = checklist()
    sequence = next(line for line in guide.splitlines() if line.startswith("**联调顺序"))
    assert sequence.index("B1") < sequence.index("O3") < sequence.index("B2")
    for text in (guide, read(DESIGN / "MinIO训练与交付闭环.md")):
        for role, actions in (
            ("reader", {"s3:GetObjectVersion"}),
            ("writer", {"s3:PutObject", "s3:GetObject", "s3:GetObjectVersion"}),
        ):
            row = next(line for line in text.splitlines() if line.startswith("| " + role + " |"))
            assert set(re.findall(r"s3:[\w*]+", row)) == actions
            if role == "writer":
                assert "HeadObject" in row


def test_preflight_is_replayable_and_warnings_reach_the_operator():
    text = checklist().splitlines()
    preflight = next(row for row in text if "☐ B4 " in row)
    submission = next(row for row in text if "☐ B5 " in row)
    form = next(row for row in text if "**F2 " in row)
    schemas = json.loads(read(DESIGN / "api/openapi.json"))["components"]["schemas"]
    report = schemas["ProductionOrderPreflightResult"]["properties"]
    assert "预检报告" in preflight
    for field in ("request_sha256", "validator_version", "validated_at"):
        assert field in report and field in preflight
    assert "完整请求快照" in submission and "idempotency_key" in submission
    assert "warning_items" in form and "error_items" in form and "提交前" in form


def test_cancel_example_sends_the_required_json_even_without_a_reason():
    doc = checklist()
    form = next(row for row in doc.splitlines() if "**F3 " in row)
    acceptance = next(row for row in doc.splitlines() if "☐ J4 " in row)
    api = json.loads(read(DESIGN / "api/openapi.json"))
    cancel = api["paths"]["/jobs/{job_id}/cancel"]["post"]
    body = cancel["requestBody"]
    schema = body["content"]["application/json"]["schema"]["$ref"].split("/")[-1]
    assert body["required"] and not api["components"]["schemas"][schema].get("required")
    assert "application/json" in form and "`{}`" in form
    for code in ("409", "422"):
        assert code in cancel["responses"] and code in acceptance


def test_frozen_handoff_is_self_contained_and_links_the_registered_pair():
    doc = checklist()
    versions = read(DOCKER / "交付版本.txt")
    catalog = re.search(r"DELIVERY_VERSIONS_\d{8}_\d+\.json", versions).group()
    registry = json.loads(read(DOCKER / catalog))
    for expected in (
        registry["catalog_revision"], registry["environment"]["delivery_version"],
        registry["release"]["delivery_version"], registry["release"]["source_commit"][:7],
        catalog, registry["current_delivery"]["acceptance_report"],
    ):
        assert expected in doc
    for path in (
        "release/source/README.md", "release/source/deployment/docker/README.md",
        "release/source/design/外部后端对接实施指南.md",
    ):
        assert path in doc
    assert "release/README.md" in doc and "versionId=" in doc


def test_teams_start_from_one_revision_not_a_historical_guide():
    revision = re.search(r"PAIR-(\d{8})\.(\d+)", checklist())
    expected = "交付与联调清单-{}-{}.md".format(*revision.groups())
    for name in (
        "README.md", "deployment/docker/README.md", "deployment/docker/SPLIT_DELIVERY.md",
        "deployment/docker/交付说明.md", "design/当前推进计划-20261124.md", "design/API接入总规范.md",
        "design/MinIO训练与交付闭环.md", "design/外部团队任务与验收清单.md",
        "design/外部后端对接实施指南.md", "design/外部前端对接实施指南.md",
        "design/最终交付清单与外部确认项.md",
    ):
        lead = "\n".join(read(ROOT / name).splitlines()[:8])
        assert re.findall(r"\]\((?:[^)]*/)?(交付与联调清单-[^)]+\.md)\)", lead) == [expected], name
    # Copied to release/README.md as well: this file must not link out of the ZIP.
    assert expected in read(DOCKER / "QUICKSTART_OFFLINE.md").split("## 1.")[0]


def test_offline_response_examples_follow_frozen_http_schemas():
    import jsonschema

    api = json.loads(read(DESIGN / "api/openapi.json"))
    folder = ROOT / "delivery/PAIR-20261214.1/07-接口响应示例"
    for path, method, status, cases in (
        ("/production-orders/validate", "post", "200", ["01-ready", "02-blocked", "03-warning"]),
        ("/production-orders", "post", "202", ["04-accepted"]),
        ("/jobs/{job_id}", "get", "200", ["05-running", "06-success", "07-failed", "08-partial"]),
    ):
        response = api["paths"][path][method]["responses"][status]
        schema = response["content"]["application/json"]["schema"]
        for case in cases:
            body = json.loads(read(folder / (case + ".json")))
            jsonschema.Draft202012Validator(dict(schema, components=api["components"])).validate(body)
    partial = json.loads(read(folder / "08-partial.json"))
    assert partial["status"] == partial["publication"]["status"] == "failed"
    assert set(partial["publication"]["objects"]) == {"model"}


def test_minio_preview_never_shares_a_copy_block_with_submission():
    blocks = re.findall(r"```bash\n(.*?)```", read(DESIGN / "MinIO训练与交付闭环.md"), re.S)
    for path in ("/production-orders", "/retry"):
        previews = [block for block in blocks if path + '/validate"' in block]
        writes = [block for block in blocks if path + '"' in block]
        assert previews and writes and not set(previews).intersection(writes)
        assert all("read -r" in block for block in writes)


def test_handoff_distinguishes_dynamic_preview_and_unscored_samples():
    contracts = json.loads(read(ROOT / "contracts/dataset-contracts.json"))["contracts"]
    for name in ("外部后端对接实施指南.md", "数据集与数据库对接规范.md"):
        guide = read(DESIGN / name)
        assert f"{len(contracts)} 类" in guide
        assert "DATASET_ARTIFACT_NOT_LOCAL" in guide
        assert "POST /production-orders/validate" in guide
    frontend = read(DESIGN / "外部前端对接实施指南.md")
    for path in (ROOT / "sample_data/minio").glob("*.json"):
        if not json.loads(read(path))["acceptance_criteria"]:
            assert path.stem in frontend and path.stem in checklist()
    for text in (frontend, checklist()):
        assert "acceptance_criteria=[]" in text and "publishable=false" in text


def test_operators_can_verify_cache_and_rehearse_model_only_publication():
    guide = read(DESIGN / "MinIO训练与交付闭环.md")
    assert "硬链接" in guide and "10001:10001" in guide
    for key in ("models/publications/*/objects/model.onnx", "model_card.json",
                "publication.status=failed", "publication.objects", "VersionId"):
        assert key in guide
    assert "J5" in guide and "隔离" in guide
