"""Generate the HTTP reference from the registered app without serving or running jobs.

Only a fresh temporary manager directory is used. --check does not modify documents.
Generated files are mechanical snapshots, not production enablement evidence.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "design" / "api"
METHODS = {"get", "post", "put", "patch", "delete", "head", "options"}
# Highlight non-JSON success responses even when OpenAPI declares them correctly.
# Errors retain the separate JSON error contract.
RESPONSE_NOTES = {
    "/jobs/{job_id}/logs": "实际成功响应为 text/event-stream（SSE），不是 JSON；见总规范的重连与终态规则。",
    "/jobs/{job_id}/model": "实际成功响应为 application/octet-stream 模型字节，不是 JSON 对象。",
    "/jobs/{job_id}/bundle": "实际成功响应为 application/zip 离线包，不是 JSON 对象。",
    "/jobs/{job_id}/fmu": "实际成功响应为 application/zip 的 FMU 文件，不是 JSON 对象。",
}


def snapshot():
    from dsnnml.service.app import create_app

    def forbidden(*args, **kwargs):
        raise AssertionError("documentation generation must never run a job")

    with tempfile.TemporaryDirectory(prefix="dsnnml-api-docs-") as directory:
        app = create_app(jobs_dir=Path(directory) / "jobs", runner=forbidden)
        try:
            spec = app.openapi()
            sources = {}
            for route in app.routes:
                endpoint = getattr(route, "endpoint", None)
                if not getattr(route, "include_in_schema", False) or endpoint is None:
                    continue
                source = inspect.getsourcefile(endpoint)
                if source:
                    relative = Path(source).resolve().relative_to(ROOT).as_posix()
                    for method in route.methods:
                        sources[(route.path, method.lower())] = relative
            assert app.state.manager.list() == [], "generation created a job"
            return spec, sources
        finally:
            app.state.manager.shutdown(wait=True)
            # Windows can defer finalization of short-lived sqlite handles
            # created while OpenAPI routes inspect the empty repository.
            del app
            gc.collect()


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", "")


def shape(schema):
    if "$ref" in schema:
        return schema["$ref"].rsplit("/", 1)[-1]
    if "anyOf" in schema or "oneOf" in schema or "allOf" in schema:
        key = next(k for k in ("anyOf", "oneOf", "allOf") if k in schema)
        return (" / " if key != "allOf" else " & ").join(shape(x) for x in schema[key])
    if schema.get("type") == "array":
        return "array<" + shape(schema.get("items", {})) + ">"
    return schema.get("type", "object（开放结构，另见领域合同）")


def constraints(schema):
    keys = ("enum", "const", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
            "minLength", "maxLength", "minItems", "maxItems", "pattern", "format", "default")
    return "; ".join(k + "=" + json.dumps(schema[k], ensure_ascii=False) for k in keys if k in schema) or "—"


def render(spec, sources):
    operations = [(path, method, op) for path, item in sorted(spec["paths"].items())
                  for method, op in sorted(item.items()) if method in METHODS]
    lines = ["# HTTP API 完整源码索引（自动生成）", "",
             "> 由 `scripts/build_api_documentation.py` 从当前注册路由和 OpenAPI 生成，不启动监听或训练。",
             "> 路由存在不等于部署已启用或业务已批准；请求模板中的占位值必须替换，不能视为领域预检通过。",
             "", "[人工接入总规范与完整流程示例](../API接入总规范.md) · [团队分工](../外部团队任务与验收清单.md) · [机器字段合同](openapi.json)", "",
             f"共 **{len(operations)}** 个 HTTP 方法/路径组合；不含框架 `/docs`、`/redoc`、`/openapi.json`。", "",
             "## 使用规则", "",
             "- 每项列出请求位置、必填条件、响应状态/媒体类型及实现文件；所有具名字段结构见下方 Schema 索引。",
             "- 文本描述保留源码原文。开放 `object` 的嵌套键仍须查能力目录/专用合同，不能自由扩展。",
             "- 这里的响应码是 OpenAPI 声明，不保证覆盖运行时全部故障；错误处理见总规范。",
             "- curl 模板不包含自动鉴权；平台网关认证由外部后端实现。请求体文件按列出的 Schema 准备。",
             "- POST 不都创建训练：校验/规划通常不建 Run；构建登记、分析任务、耦合会话可能有其它副作用，见源码摘要与专题。",
             "- CNN 单目标/多种子/双目标 TPE 均默认关闭；双目标根提交与恢复使用独立维护者开关，能力查询不代表环境或数据检查通过。", "",
             "## 方法目录", "", "| 方法与路径 | 请求体 | 响应 Schema |", "|---|---|---|"]
    for path, method, op in operations:
        body = op.get("requestBody", {}).get("content", {})
        requests = "; ".join(shape(v.get("schema", {})) for v in body.values()) or "无"
        responses = "; ".join(sorted({shape(v.get("schema", {})) for status, response in op.get("responses", {}).items()
                                      if status.startswith("2") for v in response.get("content", {}).values()})) or "见媒体类型"
        if method == "get" and path in RESPONSE_NOTES:
            responses = RESPONSE_NOTES[path]
        lines.append(f"| `{method.upper()} {path}` | {cell(requests)} | {cell(responses)} |")
    lines += ["", "## 逐接口调用合同", ""]
    for path, method, op in operations:
        lines += [f"### `{method.upper()} {path}`", "", op.get("summary", op.get("operationId", "")), ""]
        if op.get("description"):
            lines += [op["description"], ""]
        if method == "get" and path in RESPONSE_NOTES:
            lines += ["> 解码提示：" + RESPONSE_NOTES[path] + "成功媒体类型见下表；错误响应仍按 JSON 错误合同处理。", ""]
        source = sources.get((path, method))
        if source:
            lines += [f"实现：[{source}](../../{source})。", ""]
        parameters = op.get("parameters", [])
        if parameters:
            lines += ["| 参数 | 位置 | 必填 | 类型 | 限制/默认 | 说明 |", "|---|---|---|---|---|---|"]
            for p in parameters:
                s = p.get("schema", {})
                lines.append("| `{}` | {} | {} | {} | {} | {} |".format(p.get("name"), p.get("in"),
                    "是" if p.get("required") else "否", cell(shape(s)), cell(constraints(s)), cell(p.get("description", "见路径/Schema"))))
            lines.append("")
        body = op.get("requestBody", {})
        for mime, value in body.get("content", {}).items():
            lines += ["请求体：`{}`；{}；`{}`。".format(mime, "必填" if body.get("required") else "可省略", shape(value.get("schema", {}))), ""]
        lines += ["| HTTP 状态 | 媒体类型 / 数据结构 |", "|---|---|"]
        for status, response in op.get("responses", {}).items():
            media = "; ".join(mime + " / " + shape(v.get("schema", {})) for mime, v in response.get("content", {}).items())
            lines.append("| {} | {} |".format(status, cell(media or response.get("description", "无响应体"))))
        url = re.sub(r"\{([^}]+)\}", lambda m: "REPLACE_" + m.group(1).upper(), path)
        query = [p for p in parameters if p.get("in") == "query" and p.get("required")]
        if query:
            url += "?" + "&".join(p["name"] + "=REPLACE_VALUE" for p in query)
        command = f'curl -i -X {method.upper()} "${{BASE_URL}}{url}"'
        if body.get("content"):
            mime = next(iter(body["content"]))
            command += f' -H "Content-Type: {mime}" --data-binary @request.json'
        lines += ["", "调用模板（先按合同准备 `request.json` / 替换路径与查询参数）：", "", "```bash", command, "```", ""]
    lines += ["## 字段 Schema 索引", "", "类型名对应 `openapi.json#/components/schemas/<类型名>`。嵌套类型按名称继续查本节；条件组合以 JSON 原文为准。", ""]
    for name, schema in sorted(spec.get("components", {}).get("schemas", {}).items()):
        lines += [f"### `{name}`", ""]
        if schema.get("description"):
            lines += [schema["description"], ""]
        if not schema.get("properties"):
            lines += [f"类型：{shape(schema)}；{constraints(schema)}。", ""]
            continue
        lines += ["| 字段 | 必填 | 类型 | 限制/默认 | 中文说明 / 源码描述 |", "|---|---|---|---|---|"]
        for field, s in schema["properties"].items():
            lines.append("| `{}` | {} | {} | {} | {} |".format(field, "是" if field in schema.get("required", []) else "否",
                cell(shape(s)), cell(constraints(s)), cell(s.get("description", "源码未声明；参见专题/领域校验，不推断业务含义"))))
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    spec, sources = snapshot()
    outputs = {OUTPUT / "openapi.json": json.dumps(spec, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
               OUTPUT / "HTTP_API_REFERENCE.md": render(spec, sources)}
    for path, content in outputs.items():
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                raise SystemExit("stale API documentation: " + str(path.relative_to(ROOT)))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
    count = sum(method in METHODS for item in spec["paths"].values() for method in item)
    print(f"HTTP operations={count} schemas={len(spec['components']['schemas'])}; no job executed")


if __name__ == "__main__":
    main()
