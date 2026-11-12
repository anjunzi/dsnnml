"""Generated requests compile without dispatch; existing outputs never overwrite."""

import json

import pytest

from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit
from scripts.generate_cnn_tpe_architecture_samples import generate


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("adaptive", [False, True])
def test_generated_architecture_requests_compile_and_preserve_existing(tmp_path, dimension, adaptive):
    root = generate(tmp_path / "samples", dimension, adaptive=adaptive)
    order = json.loads((root / "order.json").read_text(encoding="utf-8"))
    request = json.loads((root / "submit.json").read_text(encoding="utf-8"))
    assert json.loads((root / "preflight.json").read_text(encoding="utf-8")) == {"order": order}
    TPEOrderSubmit.model_validate(request)
    compiled = prepare_tpe_order(order, root, "sample-check")
    assert compiled["spec"]["max_trials"] == (3 if adaptive else 2)
    assert len(compiled["spec"]["space"]["component_definition"]) == (16 if adaptive else 2)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    assert set(before) == {"order.json", "submit.json", "preflight.json", "grid_supervised.npz"}
    with pytest.raises(FileExistsError):
        generate(root, dimension, adaptive=adaptive)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


@pytest.mark.parametrize("dimension,adaptive", [(True, False), (0, False), (4, False), (2, 1)])
def test_invalid_sample_options_create_nothing(tmp_path, dimension, adaptive):
    with pytest.raises(ValueError):
        generate(tmp_path / "absent", dimension, adaptive=adaptive)
    assert not list(tmp_path.iterdir())
