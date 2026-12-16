"""Inventory maintained documentation and check local Markdown/HTML links and JSON.

Does not scan virtual environments, job artifacts, downloaded handoff packages or
execute HTML/JS. Binary workbooks are inventoried, not declared visually verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import zipfile
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "design" / "文档清单与维护规则.md"
SUFFIXES = {".md", ".html", ".json", ".xlsx", ".js"}


def documents():
    paths = set(ROOT.glob("*.md"))
    for folder in ("design", "contracts", "deployment", "examples", "sample_data", "benchmark"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix.lower() in SUFFIXES:
                # Example data/reports/orders are contracts/fixtures, not extra prose manuals.
                if folder in {"sample_data", "examples", "deployment", "benchmark"} and path.suffix != ".md":
                    continue
                paths.add(path)
    paths.update((ROOT / "dsnnml").rglob("README.md"))
    paths.add(INDEX)
    # Path ordering is case-insensitive on Windows, but case-sensitive on POSIX.
    # A checked-in inventory needs one host-independent repository-relative order.
    return sorted(paths, key=lambda path: path.relative_to(ROOT).as_posix())


def local_targets(path, content):
    if path.suffix == ".md":
        # Do not mistake JSON, shell examples or illustrative Markdown for links.
        text = re.sub(r"```.*?```", "", content, flags=re.S)
        return re.findall(r"\]\(([^)]+)\)", text)
    if path.suffix == ".html":
        return re.findall(r'(?:href|src)=[\"\']([^\"\']+)', content)
    return []


def delivery_guide_errors(name, content, release_version):
    """Check only current pointers. Older reports can still exist and pass link checks."""
    retired = {
        "design/外部后端对接实施指南.md": (
            "不是浏览器路径或对象存储URL", "DSNNML 当前只读取其运行环境可访问的本地路径"),
        "design/数据集与数据库对接规范.md": ("HTTP/S3 URI 均不能直接作为算法输入",),
        "design/外部前端对接实施指南.md": ("的端到端指标，否则禁用下一步",),
    }
    for rule in retired.get(name, ()):
        if rule in content:
            yield rule, f"正文仍含不适用于本次联调的限制：{rule}"
    if name not in {"README.md", "deployment/docker/README.md", "design/外部后端对接实施指南.md"}:
        return
    lead = re.split(r"(?m)^## |^\*\*以下是历史版本说明|旧版\[", content, maxsplit=1)[0]
    revision = re.search(r"-(\d{8})\.(\d+)$", release_version)
    if not revision:
        return
    for target in local_targets(Path(name), lead):
        filename = posixpath.basename(unquote(target.split("#", 1)[0].split("?", 1)[0]))
        match = re.fullmatch(r"(?:交付核对|交付与联调清单)-(\d{8}(?:-\d+)?)\.md", filename)
        if match and match[1] != "-".join(revision.groups()):
            yield filename, f"当前入口误指 {filename}，应匹配 {release_version}"


def current_guide_errors(name, content, read):
    """Check active cross-references, not dated acceptance logs or arbitrary HTML IDs."""
    if name == "design/S3生产输入接入指南.md":
        lead = "\n".join(content.splitlines()[:4])
        if "交付版本.txt" not in lead or re.search(r"20\d{6}\.\d+", lead):
            yield "S3 指南须引用交付版本.txt，不得复制修订号"
    if name == "design/API接入总规范.md":
        for target in local_targets(Path(name), content):
            path, _, anchor = target.partition("#")
            if path == "../benchmark/cifar100/README.md" and anchor:
                headings = re.findall(r"^#+ (.+)$", read(path[3:]), re.M)
                slugs = {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in headings}
                if unquote(anchor) not in slugs:
                    yield target


def audit(paths):
    errors = []
    versions = (ROOT / "deployment/docker/交付版本.txt").read_text(encoding="utf-8-sig")
    release = re.search(r"dsnnml-release\.zip：(REL-[\d.]+-\d{8}\.\d+)", versions)
    if not release:
        errors.append(("deployment/docker/交付版本.txt", "缺少服务版本"))
    for path in paths:
        if not path.exists() or path.suffix == ".xlsx":
            continue
        content = path.read_text(encoding="utf-8-sig")
        name = path.relative_to(ROOT).as_posix()
        if release:
            errors.extend((name, issue) for _, issue in delivery_guide_errors(name, content, release[1]))
        for issue in current_guide_errors(name, content, lambda p: (ROOT / p).read_text(encoding="utf-8-sig")):
            errors.append((name, issue))
        if path.suffix == ".json":
            try:
                json.loads(content)
            except ValueError as exc:
                errors.append((path.relative_to(ROOT).as_posix(), "invalid JSON: " + str(exc)))
        for target in local_targets(path, content):
            target = target.strip().strip("<>")
            if target.startswith(("#", "http:", "https:", "mailto:", "javascript:", "data:", "file:")):
                continue
            target = unquote(target.split("#", 1)[0].split("?", 1)[0])
            # Root-relative links in a reference HTML application belong to its HTTP host.
            if not target or target.startswith("/"):
                continue
            if not (path.parent / target).exists():
                errors.append((path.relative_to(ROOT).as_posix(), target))
    return errors


def registered_errata(path, version):
    """Only an external handoff for these exact frozen bytes can acknowledge a stale guide."""
    revision = re.fullmatch(r"REL-[\d.]+-(\d{8})\.(\d+)", version)
    if not revision:
        return {}
    date, number = revision.groups()
    catalog = ROOT / "deployment/docker" / f"DELIVERY_VERSIONS_{date}_{number}.json"
    doc = ROOT / "design" / f"交付与联调清单-{date}-{number}.md"
    if not catalog.is_file() or not doc.is_file():
        return {}
    release = json.loads(catalog.read_text(encoding="utf-8"))["release"]
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if release["delivery_version"] != version or release["sha256"] != digest.hexdigest():
        return {}
    rows = re.findall(r"^\| `(release/source/[^`\n]+)` \| (.+) \|$", doc.read_text(encoding="utf-8"), re.M)
    return dict(rows)


def audit_release(path, *, warnings=None):
    """Check documentation in a trusted release ZIP, without extracting or executing it."""
    errors = []
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if len(names) != len(archive.infolist()):
            return [(str(path), "duplicate ZIP entries")]
        identity = json.loads(archive.read("release/release-manifest.json"))["delivery_identity"]
        errata = None
        for name in ("release/README.md", "release/source/deployment/docker/交付版本.txt"):
            text = archive.read(name).decode("utf-8-sig")
            for field in ("release_version", "environment_version"):
                if not re.search(r"(?<![\w.-])" + re.escape(identity[field]) + r"(?![\w.-])", text):
                    errors.append((name, field))
        for name in sorted(names):
            if not name.endswith((".md", ".html")):
                continue
            content = archive.read(name).decode("utf-8-sig")
            if name == "release/README.md" or name.startswith("release/source/"):
                relative_name = "README.md" if name == "release/README.md" else name[len("release/source/"):]
                for marker, issue in delivery_guide_errors(relative_name, content, identity["release_version"]):
                    if warnings is not None and errata is None:
                        errata = registered_errata(path, identity["release_version"])
                    if warnings is not None and marker in errata.get(name, ""):
                        warnings.append((name, issue, errata[name]))
                    else:
                        errors.append((name, issue))
            if name.startswith("release/source/"):
                def read_source(relative):
                    entry = "release/source/" + relative
                    return archive.read(entry).decode("utf-8-sig") if entry in names else ""

                for issue in current_guide_errors(name[len("release/source/"):], content, read_source):
                    errors.append((name, issue))
            for link in local_targets(Path(name), content):
                target = link.strip().strip("<>")
                if target.startswith(("/", "http:", "https:", "mailto:", "javascript:", "data:", "file:")):
                    continue
                relative = unquote(target.split("#", 1)[0].split("?", 1)[0])
                resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), relative))
                if relative and resolved not in names and not any(f.startswith(resolved + "/") for f in names):
                    errors.append((name, link))
    return errors


def role(path):
    relative = path.relative_to(ROOT).as_posix()
    if relative in {"CODEX_RECONCILIATION.md", "design/BASE-03b_安装交付一致性.md",
                    "design/阶段收敛与Git审查清单-20261128.md"}:
        return "候选/需求证据台账", "按原候选保留；下一步只见当前推进计划，不转计生产资格"
    if "历史" in path.stem or "20260909" in path.stem:
        return "历史证据", "保留；不作为当前接入开关或完成状态"
    if path.suffix == ".xlsx":
        return "历史任务分解工作簿", "保留原表；当前分工使用外部团队任务与验收清单，非本轮状态台账"
    if path.suffix in {".html", ".js"}:
        return "参考原型/可视说明", "非正式前端；交互可用不证明算法可提交"
    if relative.startswith("design/api/"):
        return "源码生成接口参考", "由生成器更新；不得手改、不得代表部署已启用"
    if path.suffix == ".json":
        return "机器合同/样例", "校验JSON；与读取器、Schema和实际预检配套"
    if relative.startswith("deployment/"):
        return "维护者部署指南", "不等于本轮已部署或已冻结"
    if relative.startswith("benchmark/"):
        return "模型效果基准说明", "明确数据来源、切分与可复现验收，不替代领域实测"
    if relative.startswith(("sample_data/", "examples/")):
        return "最小样例说明", "验链路，不保证业务精度；执行前核对副作用"
    if "计划" in path.stem or "待确认" in path.stem or "台账" in path.stem:
        return "开发计划/状态", "已完成需源码及当批测试证据；保留未验项"
    return "当前规范/专题说明", "先查API总规范，再按具体算法专题；日期段落是历史进展"


def render(paths):
    import os
    lines = ["# 文档清单与维护规则", "", "此清单由 `scripts.audit_documentation` 机械生成。", "",
             "## 阅读入口与权威顺序", "",
             "1. 对外接入先读 [API接入总规范](API接入总规范.md) 与 [团队任务清单](外部团队任务与验收清单.md)。",
             "2. 当前部署的能力目录、OpenAPI 和真实预检决定可用范围；工作区生成快照不能代表已部署版本。",
             "3. 单模型/固定组合/数据/恢复的精确语义查对应专题；历史批次中的未开放或通过不能覆盖新状态。",
             "4. 当前顺序只见 [唯一执行队列](当前推进计划-20261124.md)；[基线](项目当前状态与交付基线.md)、[待办](未完成开发与待确认清单.md)、[演进台账](算法服务演进计划.md)区分摘要与历史，不另建队列。",
             "5. 原型、WBS与历史快照保留设计依据，不作为当前全部完成或生产批准的证明。", "",
             "## 检查范围与限制", "",
             "覆盖根目录 Markdown、design 全部 Markdown/HTML/JS/JSON/XLSX、contracts 文本合同，以及 deployment/examples/sample_data/benchmark 下 Markdown 和 dsnnml 下 README。",
             "不扫描虚拟环境、运行产物、下载交接包；不执行原型JS、不跟踪远程链接、不声称完成全部HTML浏览器或工作簿视觉验收。",
             "检查本地链接目标及JSON语法，不能替代全部正文语义、锚点、算法全链或部署验收。", "",
             "## 维护规则", "",
             "- 新增接口必须同时更新源码字段说明、能力门禁、示例和生成快照；不得只在历史进度段落中追加。",
             "- 当前结论置于正文开头；大量阶段日志保留为历史，避免重复维护接口表。",
             "- 固定配方、单模型内部结构、业务保存组件三个层次分别说明。",
             "- 未完成或未验证项保持明确；不删除失败证据以获得干净状态。",
             "- 本清单可重建：`python -m scripts.audit_documentation`；只检查：追加 `--check`。", "",
             "## 文件清单", "", f"共 {len(paths)} 项（包含本索引）；分类不代表逐项功能已验收。", "",
             "| 文件 | 用途 | 维护/使用口径 |", "|---|---|---|"]
    for path in paths:
        kind, guidance = role(path)
        relative = path.relative_to(ROOT).as_posix()
        link = Path(os.path.relpath(path, INDEX.parent)).as_posix()
        lines.append(f"| [{relative}]({link}) | {kind} | {guidance} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--release-zip", type=Path, help="Audit release links and versions, read-only")
    args = parser.parse_args()
    if args.release_zip:
        warnings = []
        errors = audit_release(args.release_zip, warnings=warnings)
        print(json.dumps({"errors": errors, "warnings": warnings}, ensure_ascii=False))
        raise SystemExit(bool(errors))
    paths = documents()
    content = render(paths)
    if not args.check:
        with INDEX.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    errors = audit(paths)
    if args.check and (not INDEX.exists() or INDEX.read_text(encoding="utf-8") != content):
        errors.append((INDEX.relative_to(ROOT).as_posix(), "inventory stale"))
    print(json.dumps({"files": len(paths), "errors": errors}, ensure_ascii=False, indent=2))
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
