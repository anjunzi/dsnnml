"""Owned synthetic inputs shared by explicit CNN publication failure windows.

No network, training, deployment or credentials are accessed by source_request.
cnn_temporal_request uses the existing read-only HTTP source validation contract.
"""

import json

from dsnnml.domain.artifacts import ArtifactRef


def validate_variant(config, variant, *, saved_lstm=False):
    scope = "cnn_saved_lstm" if saved_lstm else "custom_cnn_preset_lstm" if variant else None
    version = "v6" if saved_lstm else "v5" if variant else "v4"
    if (type(saved_lstm) is not bool or variant not in (None, "custom1d", "custom2d", "custom3d")
            or config.execution_shape != "cnn_temporal_v1" or config.component is not None
            or config.variant_scope != scope or config.contract_version != version):
        raise ValueError("CNN acceptance selection differs from approved output scope")


def source_request(output, variant, *, idempotency_key):
    if variant not in {None, "custom1d", "custom2d", "custom3d"}:
        raise ValueError("unsupported CNN acceptance variant")
    if variant in {"custom1d", "custom3d"}:
        from scripts.generate_cnn_nd_samples import generate

        sample = generate(output / "nd-sample", 1 if variant == "custom1d" else 3)
        body = json.loads((sample / "production_order.json").read_text("utf-8"))
        data = ArtifactRef.from_value(body["data_bindings"]["cnn.training_data"]).local_path()
    else:
        from tests.service.cnn_publication_support import _data, _request

        data = _data(output / "source-cnn.npz")
        body = _request(data)
        parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
        parameters.update(input_variables=["temperature", "pressure"],
                          output_variables=["mean_temperature", "mean_pressure"], grid_height=3, grid_width=4)
        if variant:
            from tests.service.test_cnn_design import apply_definition

            apply_definition(parameters)
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    body.update(initialization_policy="fresh", device="cpu", idempotency_key=idempotency_key)
    return body, data


def cnn_temporal_request(api, source, output, variant, *, saved_lstm=False):
    if type(saved_lstm) is not bool or variant not in (None, "custom1d", "custom2d", "custom3d"):
        raise ValueError("unsupported CNN acceptance variant")
    if variant not in {"custom1d", "custom3d"}:
        from tests.service.cnn_publication_support import cnn_request

        body = cnn_request(api, source, output)
    else:
        from tests.service.cnn_publication_support import OPTIONS, recipe

        validation = json.loads((output / "nd-sample/temporal_validation.json").read_text("utf-8"))
        response = api.post(f"/jobs/{source.name}/cnn-temporal-source/validate", json=validation)
        assert response.status_code == 200 and response.json()["valid"], response.text
        graph = recipe(source.name, response.json()["report"]["source"]["source_identity"], validation["parameters"])
        graph["nodes"][1]["parameters"] = dict(OPTIONS, epochs=1)
        body = dict(name="CNN ND publication", initialization_policy="fresh", recipe_snapshot=graph,
                    data_bindings={"cnn.training_data": validation["artifact"]}, device="cpu",
                    requested_delivery_format="onnx",
                    delivery_options={"onnx_simplify": False, "fmu_readiness_check": False})
    if saved_lstm:
        from tests.domain.lstm_sample import cnn_temporal_parameters

        body["recipe_snapshot"]["nodes"][1]["parameters"] = dict(
            cnn_temporal_parameters(), epochs=1)
    return body
