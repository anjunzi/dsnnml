"""Real FMI 2.0 CS packages for bounded single-input/output stateless ONNX."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def available():
    from importlib.util import find_spec

    return all(find_spec(name) is not None for name in ("pythonfmu", "fmpy", "lxml"))


def build_verified_fmu(model_path, destination, *, check=lambda point: None):
    import numpy as np
    import onnxruntime as ort
    from fmpy import extract, platform, read_model_description
    from fmpy.fmi2 import FMU2Slave
    from pythonfmu.builder import FmuBuilder

    model_path, destination = Path(model_path), Path(destination)
    if not model_path.is_file() or model_path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("FMU requires a local ONNX model <=128 MiB")
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("FMU v1 supports one stateless input and output, not recurrent state tensors")
    for value in inputs + outputs:
        if value.type != "tensor(float)" or len(value.shape) != 2 or type(value.shape[1]) is not int or not 1 <= value.shape[1] <= 4096:
            raise ValueError("FMU requires float32 [batch, fixed width<=4096] tensors")
        if isinstance(value.shape[0], int) and value.shape[0] != 1:
            raise ValueError("FMU must support batch one")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    spec = {"schema": "dsnnml-stateless-fmi2-v1", "input_name": inputs[0].name, "output_name": outputs[0].name,
        "input_width": inputs[0].shape[1], "output_width": outputs[0].shape[1], "model_sha256": digest,
        "input_mapping": "x_i = ONNX input row column i", "output_mapping": "y_i = ONNX output row column i",
        "step_semantics": "stateless sample-and-evaluate; dt does not integrate a differential equation",
        "requires_execution_tool": True, "host_requirements": ["Python 3.8", "numpy==1.24.4", "onnxruntime==1.19.2"]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fmu-build-", dir=destination.parent) as raw:
        work = Path(raw)
        shutil.copyfile(model_path, work / "model.onnx")
        (work / "interface.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        (work / "requirements.txt").write_text("numpy==1.24.4\nonnxruntime==1.19.2\n", encoding="utf-8")
        script = work / ("dsnnml_fmu_" + digest[:20] + ".py")
        script.write_text(Path(__file__).with_name("stateless_template.txt").read_text(encoding="utf-8"), encoding="utf-8")
        check("fmu_before_build")
        package = FmuBuilder.build_FMU(script, dest=work, project_files=[work / name for name in ("model.onnx", "interface.json", "requirements.txt")],
            needsExecutionTool=True, canHandleVariableCommunicationStepSize=True,
            canGetAndSetFMUstate=False, canSerializeFMUstate=False)
        description = read_model_description(str(package), validate=True)
        unpacked = extract(str(package), unzipdir=str(work / "unpacked"))
        instance = FMU2Slave(guid=description.guid, unzipDirectory=unpacked,
            modelIdentifier=description.coSimulation.modelIdentifier, instanceName="verification")
        instantiated = False
        try:
            check("fmu_before_native_validation")
            instance.instantiate()
            instantiated = True
            instance.setupExperiment(startTime=0.)
            instance.enterInitializationMode()
            instance.exitInitializationMode()
            xrefs = list(range(spec["input_width"]))
            yrefs = list(range(spec["input_width"], spec["input_width"] + spec["output_width"]))
            for index, value in enumerate((0., .25, -.25)):
                check("fmu_native_step")
                x = np.full((1, len(xrefs)), value, dtype=np.float32)
                instance.setReal(xrefs, x[0].tolist())
                instance.doStep(currentCommunicationPoint=float(index), communicationStepSize=1.)
                actual = np.asarray(instance.getReal(yrefs))
                expected = session.run(None, {spec["input_name"]: x})[0][0]
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
            instance.terminate()
        finally:
            if instantiated:
                instance.freeInstance()
            else:
                # FMU2Slave loads its DLL in the constructor, before instantiate().
                # Cancellation/instantiation failure must release that handle too.
                instance.freeLibrary()
        check("fmu_before_publish")
        os.replace(package, destination)
    return {"fmi_version": "2.0", "interface_type": "CoSimulation", "validated_platform": platform,
        "native_load_and_steps": "passed", "parity_samples": 3, "interface": spec,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(), "production_approved": False}


def execute_optional_fmu(context, *, handler):
    """Run inside the existing node process; never evaluate a user Python script."""
    result = handler(context)
    if context.runtime is None or context.runtime.metadata.get("requested_delivery_format") != "fmu":
        return result
    if not available():
        raise ValueError("FMU packaging requires the optional fmu dependencies")
    root = context.runtime.local_workspace()
    def check(point):
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested(point)
    destination = root / "fmu/model.fmu"
    report = build_verified_fmu(result.artifacts["model"], destination, check=check)
    result.artifacts["fmu"] = str(destination)
    result.outputs["summary"]["fmu_package"] = report
    from dsnnml.fmu.reuse import descriptor

    result.outputs["fmu_reuse"] = descriptor(context, report)
    from dsnnml.service.temporal_field_execution import _json
    for path in {Path(result.artifacts["base_card"]), root / "card.json"}:
        card = json.loads(path.read_text(encoding="utf-8"))
        card["artifacts"]["fmu"] = str(destination)
        card.setdefault("extra", {})["fmu_package"] = report
        _json(path, card)
    return result
