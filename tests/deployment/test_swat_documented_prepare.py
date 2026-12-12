"""Exercise the documented synthetic preparation arguments without training."""
import json
import re
import shlex
import sys
from pathlib import Path

from scripts import prepare_swat_benchmark as bench


def test_documented_fixture_command_uses_disjoint_new_directories(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    text = (root / "benchmark/swat-a1/README.md").read_text("utf-8")
    commands = re.findall(r"```bash\n(.*?)```", text, flags=re.S)
    command = next(value for value in commands if "--fixture-dir" in value)
    args = shlex.split(command.replace("\\\n", " "))
    args = args[args.index("scripts.prepare_swat_benchmark") + 1:]
    raw = Path(args[args.index("--fixture-dir") + 1])
    output = Path(args[args.index("--output") + 1])
    assert raw != output and raw not in output.parents and output not in raw.parents
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["prepare_swat_benchmark", *args])
    bench.main()
    request = json.loads((output / "production_order.local.json").read_bytes())
    assert request["data_bindings"]["detector.training_data"]["metadata"]["synthetic"] is True
    assert (raw / "normal.csv").is_file()
    assert not (output / "runs").exists()
