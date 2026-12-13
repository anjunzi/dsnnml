"""Read-only handoff checks. Run directly, without pytest hooks or dsnnml imports.

Only local text/AST/JSON Schema is inspected: no Torch, service, model, training,
GPU, subprocess, network, database or artifact generation.
"""

import ast
import copy
import json
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

try:
    from jsonschema import Draft202012Validator, ValidationError
except ImportError:
    Draft202012Validator = None


ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return (ROOT / path).read_text(encoding="utf-8-sig")


def tree(path):
    return ast.parse(read(path))


def named(node, kind, name):
    return next(item for item in ast.walk(node) if isinstance(item, kind) and item.name == name)


def call_name(call):
    return call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.pages, self.links = [], [], []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if "data-page" in attrs:
            self.pages.append(attrs["data-page"])
        if tag == "a" and "href" in attrs:
            self.links.append(attrs["href"])


class CNNHandoffStaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.description = json.loads(read("contracts/cnn-actual-structure.json"))
        cls.schema = json.loads(read("contracts/cnn-actual-structure.schema.json"))

    @unittest.skipIf(Draft202012Validator is None, "optional documentation validator jsonschema unavailable; no dependency installed")
    def test_schema_and_fail_closed_roles(self):
        Draft202012Validator.check_schema(self.schema)
        validator = Draft202012Validator(self.schema)
        validator.validate(self.description)
        for key, value in (("request_contract", True), ("definition_role", "target"),
                           ("verification", "runtime_verified"), ("dropout", 0.2)):
            with self.subTest(key=key):
                invalid = copy.deepcopy(self.description)
                invalid[key] = value
                with self.assertRaises(ValidationError):
                    validator.validate(invalid)

    def test_constructor_layer_order_and_options(self):
        model = named(tree("dsnnml/models/cnn_field.py"), ast.ClassDef, "CNNFieldEncoder")
        constructor = named(model, ast.FunctionDef, "__init__")
        loop = next(item for item in ast.walk(constructor) if isinstance(item, ast.For))
        layers = loop.body[0].value.elts
        self.assertEqual([call_name(x) for x in layers], ["Conv2d", "BatchNorm2d", "ReLU"])
        self.assertEqual([m["type"] for m in self.description["modules"]],
                         ["Conv2d", "BatchNorm2d", "ReLU", "AdaptiveAvgPool2d", "Tensor.flatten", "Linear"])
        self.assertEqual([m["id"] for m in self.description["modules"]],
                         ["conv.{3*i}", "conv.{3*i+1}", "conv.{3*i+2}", "pool", "encode.flatten", "head"])
        expected_layers = ast.parse(
            "[nn.Conv2d(c_in,c_out,kernel_size=k,padding=pad),"
            "nn.BatchNorm2d(c_out),nn.ReLU(inplace=True)]", mode="eval").body
        self.assertEqual(ast.dump(loop.body[0].value), ast.dump(expected_layers))
        calls = [x for x in ast.walk(constructor) if isinstance(x, ast.Call)]
        self.assertFalse({"Dropout", "Dropout2d", "MaxPool2d"} & {call_name(x) for x in calls})
        pool = next(x for x in calls if call_name(x) == "AdaptiveAvgPool2d")
        self.assertEqual(ast.literal_eval(pool.args[0]), 1)
        self.assertEqual(len([x for x in calls if call_name(x) == "Linear"]), 1)
        head = next(x for x in calls if call_name(x) == "Linear")
        self.assertEqual(ast.dump(head), ast.dump(ast.parse(
            "nn.Linear(self.feature_dim, config.n_outputs)", mode="eval").body))
        expected_assignments = ast.parse(
            "k, pad = config.kernel_size, config.kernel_size // 2\n"
            "c_in = config.in_channels\nself.conv = nn.Sequential(*blocks)\n"
            "self.feature_dim = config.channels[-1]").body
        assignments = [ast.dump(x) for x in constructor.body if isinstance(x, ast.Assign)]
        for assignment in expected_assignments:
            self.assertIn(ast.dump(assignment), assignments)
        self.assertEqual(ast.dump(loop.body[-1]), ast.dump(ast.parse("c_in = c_out").body[0]))

    def test_schema_references_and_required_fields_without_optional_validator(self):
        # Structural consistency only, not a substitute for the optional full Draft validator.
        self.assertEqual(set(self.schema["required"]), set(self.schema["properties"]))
        self.assertEqual(set(self.description), set(self.schema["required"]))

        def visit(node):
            if isinstance(node, dict):
                if "$ref" in node:
                    self.assertTrue(node["$ref"].startswith("#/$defs/"))
                    self.assertIn(node["$ref"].split("/")[-1], self.schema["$defs"])
                if "required" in node:
                    self.assertEqual(len(node["required"]), len(set(node["required"])))
                    self.assertTrue(set(node["required"]).issubset(node["properties"]))
                for value in node.values():
                    visit(value)
            elif isinstance(node, list):
                for value in node:
                    visit(value)
        visit(self.schema)

    def test_forward_connections_and_flatten(self):
        model = named(tree("dsnnml/models/cnn_field.py"), ast.ClassDef, "CNNFieldEncoder")
        encode = named(model, ast.FunctionDef, "encode")
        forward = named(model, ast.FunctionDef, "forward")
        for method, source in ((encode, "h = self.conv(x)\nreturn self.pool(h).flatten(1)"),
                               (forward, "feat = self.encode(x)\nreturn self.head(feat) if self.head is not None else feat")):
            self.assertEqual([ast.dump(x) for x in method.body[1:]],
                             [ast.dump(x) for x in ast.parse(source).body])

    def test_defaults_and_all_registered_fields(self):
        runtime = named(tree("dsnnml/domain/cnn_parameters.py"), ast.FunctionDef, "normalize_cnn_parameters")
        defaults = next(x.value for x in runtime.body if isinstance(x, ast.Assign)
                        and isinstance(x.targets[0], ast.Name) and x.targets[0].id == "defaults")
        self.assertEqual(ast.literal_eval(defaults), self.description["production_defaults"])
        catalog = tree("dsnnml/domain/component_registry.py")
        cnn = next(x for x in ast.walk(catalog) if isinstance(x, ast.Call)
                   and call_name(x) == "ComponentCapability"
                   and any(k.arg == "component" and isinstance(k.value, ast.Constant)
                           and k.value.value == "CNNFieldEncoder"
                           for k in x.keywords))
        kwargs = {k.arg: k.value for k in cnn.keywords}
        self.assertEqual(ast.literal_eval(kwargs["default_parameters"]), ast.literal_eval(defaults))
        self.assertEqual(set(ast.literal_eval(kwargs["parameter_types"])), set(self.description["parameter_mapping"]))
        config = named(tree("dsnnml/models/cnn_field.py"), ast.ClassDef, "CNNFieldConfig")
        channels = next(x for x in config.body if isinstance(x, ast.AnnAssign) and x.target.id == "channels")
        self.assertEqual(ast.literal_eval(channels.value.keywords[0].value.body),
                         self.description["library_default_channels"])

    def test_export_wrapper_and_normalization(self):
        wrapper = named(tree("dsnnml/service/cnn_execution.py"), ast.ClassDef, "PhysicalGridRegressor")
        init = named(wrapper, ast.FunctionDef, "__init__")
        buffers = [ast.literal_eval(x.args[0]) for x in ast.walk(init)
                   if isinstance(x, ast.Call) and call_name(x) == "register_buffer"]
        self.assertEqual(buffers, self.description["state"]["normalization_fields"])
        forward = named(wrapper, ast.FunctionDef, "forward")
        expected = ast.parse(
            "grids = grids.reshape(-1, data.in_channels, *data.spatial_shape)\n"
            "normalized_grids = (grids - self.input_mean) / self.input_scale\n"
            "return self.regressor(normalized_grids) * self.output_scale + self.output_mean")
        self.assertEqual([ast.dump(x) for x in forward.body], [ast.dump(x) for x in expected.body])

    def test_candidate_state_policy_separates_selection_and_default(self):
        execution = tree("dsnnml/service/cnn_execution.py")
        method = named(execution, ast.FunctionDef, "_execute_dataset")
        adam = next(x for x in ast.walk(method) if isinstance(x, ast.Call) and call_name(x) == "Adam")
        self.assertEqual(ast.dump(adam.args[0]), ast.dump(ast.parse("(p for p in model.parameters() if p.requires_grad)", mode="eval").body))
        loader = named(tree("dsnnml/service/cnn_incremental.py"), ast.FunctionDef, "load_parent")
        state = next(x.value for x in loader.body if isinstance(x, ast.Assign)
                     and isinstance(x.targets[0], ast.Name) and x.targets[0].id == "state")
        expected = ast.parse('{name: torch.zeros_like(value) if name.endswith("num_batches_tracked") '
                             'and (reset_counters is None or name in reset_counters) else value '
                             'for name, value in inherited_state.items()}', mode="eval").body
        self.assertEqual(ast.dump(state), ast.dump(expected))
        self.assertIn('cnn_training_mode(model, update_plan)', read("dsnnml/service/cnn_execution.py"))
        update_source = read("dsnnml/training/cnn_update.py")
        self.assertIn('model.train()', update_source)
        self.assertIn('if plan is None:', update_source)
        self.assertIn('parameter.requires_grad_(name in selected)', update_source)
        self.assertIn('module.eval()', update_source)
        self.assertEqual(self.description["state"]["candidate_update_scope"], "default_all_parameters_or_explicit_selection")
        self.assertTrue(self.description["state"]["partial_weight_loading"])
        self.assertIn('prepare_cnn_transfer', read("dsnnml/service/cnn_incremental.py"))
        self.assertIn('cnn-module-transfer-v1', read("dsnnml/domain/cnn_transfer.py"))

    def test_count_example_and_shape_pattern(self):
        example = self.description["parameter_count_example"]
        widths = [example["in_channels"]] + example["channels"]
        total = sum(b * a * example["kernel_size"] ** 2 + 3 * b for a, b in zip(widths, widths[1:]))
        total += example["n_outputs"] * (widths[-1] + 1)
        self.assertEqual(total, example["trainable_parameters"])
        self.assertEqual(2 * sum(widths[1:]) + len(widths) - 1, example["bn_buffer_elements"])
        shapes = [(m["input"], m["output"]) for m in self.description["modules"]]
        self.assertEqual(shapes, [("(B,C_prev,H,W)", "(B,C_i,H,W)"),
                                 ("(B,C_i,H,W)", "(B,C_i,H,W)"),
                                 ("(B,C_i,H,W)", "(B,C_i,H,W)"),
                                 ("(B,C_last,H,W)", "(B,C_last,1,1)"),
                                 ("(B,C_last,1,1)", "(B,C_last)"),
                                 ("(B,C_last)", "(B,K)")])

    def test_reconciliation_covers_all_29_requirements(self):
        expected = {"PROD-01", "PROD-02", "DATA-01", "DATA-02", "DES-01", "DES-02", "DES-03", "DES-04",
                    "PAR-01", "CNN-01", "CNN-02", "TRAIN-01", "TRAIN-02", "TRAIN-03", "POD-01", "POD-02",
                    "ONNX-01", "ONNX-02", "OPT-01", "OPT-02", "OPT-03", "OPT-04", "STATE-01", "EVAL-01",
                    "EVAL-02", "ASSET-01", "OPS-01", "ENG-01", "ENG-02"}
        # Batch logs may legitimately mention an ID again; uniqueness applies to
        # the original reconciliation matrix, not all later progress tables.
        matrix = read("CODEX_RECONCILIATION.md").split("## 2. 逐项对照（29/29）", 1)[1].split("## 3.", 1)[0]
        actual = re.findall(r"^\| ([A-Z]+-\d{2}) ", matrix, flags=re.MULTILINE)
        self.assertEqual(set(actual), expected)
        self.assertEqual(len(actual), 29)
        for path in self.description["source_paths"]:
            self.assertTrue((ROOT / path).is_file(), path)

    def test_reference_html_navigation_and_local_links(self):
        for path in ("design/产品原型_DSNNML平台.html", "design/用户手册_DSNNML平台.html"):
            with self.subTest(path=path):
                page = Page()
                page.feed(read(path))
                self.assertEqual(len(page.ids), len(set(page.ids)))
                self.assertTrue(set(page.pages).issubset(page.ids))
                for link in page.links:
                    if link.startswith("#"):
                        self.assertIn(link[1:], page.ids)
                    elif not re.match(r"[a-z]+:", link):
                        self.assertTrue((ROOT / path).parent.joinpath(link.split("#")[0]).is_file(), link)


if __name__ == "__main__":
    unittest.main(verbosity=2)
