"""Generate/check CNN definition JSON from the pure runtime contract (no Torch)."""

import argparse
import json
from pathlib import Path

from dsnnml.domain.cnn_architecture import cnn_definition_schema, validate_cnn_definition

ROOT = Path(__file__).resolve().parents[1]


def documents():
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema",
              "title": "DSNNML controlled CNN component definition", **cnn_definition_schema()}
    example = validate_cnn_definition({
        "schema_version": "1.0", "component_id": "custom:thermal-cnn", "component_version": "1",
        "display_name": "温度场自定义 CNN", "base_component": "CNNFieldEncoder",
        "architecture": {"contract": "cnn-sequential-v1", "global_pool": "avg",
            "blocks": [
                {"out_channels": 4, "kernel_size": 3, "batch_norm": True, "activation": "relu"},
                {"out_channels": 6, "kernel_size": 1, "batch_norm": False, "activation": "tanh"}],
            "head": {"hidden_dims": [5], "activation": "relu", "dropout": 0.2}},
    }, require_digest=False)
    return {"contracts/cnn-component-definition.schema.json": schema,
            "contracts/examples/cnn-component-definition.json": example}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, value in documents().items():
        content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        target = ROOT / name
        if args.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != content:
                raise SystemExit("CNN definition contract differs: " + name)
        else:
            target.write_text(content, encoding="utf-8")
    print("CNN definition schema/example match runtime contract." if args.check else "Generated CNN definition schema/example.")


if __name__ == "__main__":
    main()
