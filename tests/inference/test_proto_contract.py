"""Public gRPC contract snapshots.

These tests freeze wire-visible names and field numbers while allowing
comments, generated-code layout, and server internals to evolve.
"""

from __future__ import annotations

from pathlib import Path

from google.protobuf.descriptor_pb2 import FileDescriptorProto, FileDescriptorSet
from grpc_tools import protoc

from dsnnml.inference import inference_pb2 as pb

EXPECTED_METHODS = [
    ("ListModels", "Empty", "ModelList"),
    ("CreateSession", "CreateSessionRequest", "SessionInfo"),
    ("Step", "StepRequest", "StepResponse"),
    ("ResetSession", "SessionRef", "SessionInfo"),
    ("CloseSession", "SessionRef", "Ack"),
    ("GetStats", "SessionRef", "SessionStats"),
    ("Predict", "PredictRequest", "PredictResponse"),
]

EXPECTED_FIELDS = {
    "Empty": [],
    "ModelInfo": [
        ("model_id", 1),
        ("kind", 2),
        ("input_dim", 3),
        ("output_dim", 4),
    ],
    "ModelList": [("models", 1)],
    "CreateSessionRequest": [("model_id", 1)],
    "SessionInfo": [
        ("session_id", 1),
        ("model_id", 2),
        ("kind", 3),
        ("input_dim", 4),
        ("output_dim", 5),
    ],
    "SessionRef": [("session_id", 1)],
    "StepRequest": [("session_id", 1), ("inputs", 2)],
    "StepResponse": [("outputs", 1), ("latency_us", 2)],
    "PredictRequest": [("model_id", 1), ("inputs", 2), ("batch", 3)],
    "PredictResponse": [("outputs", 1), ("batch", 2), ("latency_us", 3)],
    "Ack": [("ok", 1)],
    "SessionStats": [
        ("count", 1),
        ("p50_us", 2),
        ("p95_us", 3),
        ("p99_us", 4),
    ],
}


def _signature(descriptor: FileDescriptorProto):
    service = next(
        item for item in descriptor.service
        if item.name == "InferenceService"
    )
    methods = [
        (
            method.name,
            method.input_type.rsplit(".", 1)[-1],
            method.output_type.rsplit(".", 1)[-1],
        )
        for method in service.method
    ]
    fields = {
        message.name: [
            (field.name, field.number, field.label, field.type)
            for field in message.field
        ]
        for message in descriptor.message_type
    }
    return methods, fields


def test_public_method_and_field_numbers_are_stable():
    service = pb.DESCRIPTOR.services_by_name["InferenceService"]
    methods = [
        (
            method.name,
            method.input_type.name,
            method.output_type.name,
        )
        for method in service.methods
    ]
    fields = {
        name: [(field.name, field.number) for field in message.fields]
        for name, message in pb.DESCRIPTOR.message_types_by_name.items()
    }

    assert methods == EXPECTED_METHODS
    assert fields == EXPECTED_FIELDS


def test_proto_source_matches_checked_in_generated_descriptor(tmp_path):
    proto_path = (
        Path(__file__).parents[2]
        / "dsnnml"
        / "inference"
        / "protos"
        / "inference.proto"
    )
    descriptor_path = tmp_path / "inference.pb"
    result = protoc.main(
        [
            "grpc_tools.protoc",
            f"--proto_path={proto_path.parent}",
            f"--descriptor_set_out={descriptor_path}",
            proto_path.name,
        ]
    )
    assert result == 0

    source_set = FileDescriptorSet()
    source_set.ParseFromString(descriptor_path.read_bytes())
    source_descriptor = source_set.file[0]

    generated_descriptor = FileDescriptorProto()
    pb.DESCRIPTOR.CopyToProto(generated_descriptor)

    assert _signature(source_descriptor) == _signature(generated_descriptor)
