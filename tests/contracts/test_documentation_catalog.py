"""Keep handoff summaries tied to actual samples and runtime catalogs."""

from __future__ import annotations

import json
import re
from pathlib import Path

from dsnnml.domain.component_registry import component_catalog
from dsnnml.service.checkpoint_index import _EPOCH_COMPONENTS

ROOT = Path(__file__).resolve().parents[2]


def test_sample_readme_counts_and_coverage_match_production_orders():
    directory = ROOT / "sample_data"
    readme = (directory / "README.md").read_text(encoding="utf-8")
    orders = sorted(directory.glob("minimal_*/production_order*.json"))
    groups = {path.parent.name for path in orders}
    rows = re.findall(r"^\| `(minimal_\w+)` \| (\d+) \|", readme, re.MULTILINE)
    assert len(rows) == len(groups)
    assert {name for name, _ in rows} == groups
    for name, count in rows:
        assert int(count) == sum(path.parent.name == name for path in orders)
        assert (directory / name / "README.md").is_file()
    components = {
        node["component"] for path in orders
        for node in json.loads(path.read_text(encoding="utf-8"))["recipe_snapshot"]["nodes"]
    }
    production = {item.component for item in component_catalog(status="production")}
    assert components == production
    assert f"提供 {len(groups)} 组合成数据和 {len(orders)} 张" in readme
    assert f"全部 {len(production)} 个" in readme
    scripts = re.findall(r"scripts\\(verify_minimal_\w+\.py)", readme)
    assert len(scripts) == len(set(scripts)) == len(groups)
    assert set(scripts) == {path.name for path in (ROOT / "scripts").glob("verify_minimal_*.py")}


def test_component_ledger_documents_all_epoch_components_and_data_contracts():
    ledger = (ROOT / "组件开发台账.md").read_text(encoding="utf-8")
    epoch_row = next(line for line in ledger.splitlines() if line.startswith("| epoch 续训 |"))
    assert set(re.findall(r"`(\w+)`", epoch_row)) == _EPOCH_COMPONENTS
    binding_row = next(line for line in ledger.splitlines() if line.startswith("| 输入绑定 |"))
    catalog = json.loads((ROOT / "contracts/dataset-contracts.json").read_text(encoding="utf-8"))
    documented = set(re.findall(r"`([\w-]+-v\d+)`", binding_row))
    assert documented == {item["contract_id"] for item in catalog["contracts"]}
