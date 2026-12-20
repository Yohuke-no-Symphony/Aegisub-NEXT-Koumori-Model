import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from koumori.ml.acceleration_export import TrainingCalibrationReader, export_encoder_variant
from koumori.ml.export import file_hash


@pytest.fixture
def package(tmp_path: Path) -> Path:
    root = tmp_path / "base"
    root.mkdir()
    graph = helper.make_graph(
        [helper.make_node("ReduceMean", ["mel", "axes"], ["mean"], keepdims=1),
         helper.make_node("Mul", ["mean", "scale"], ["scaled"]),
         helper.make_node("Expand", ["scaled", "shape"], ["hidden"])],
        "encoder", [helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, 80, 3000])],
        [helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, 1500, 768])],
        [numpy_helper.from_array(np.array([1, 2], dtype=np.int64), "axes"),
         numpy_helper.from_array(np.array([[[0.5]]], dtype=np.float32), "scale"),
         numpy_helper.from_array(np.array([1, 1500, 768], dtype=np.int64), "shape")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.save(model, root / "encoder.onnx")
    (root / "manifest.json").write_text(json.dumps({
        "modelId": "frozen", "encoderFile": "encoder.onnx", "encoderSha256": file_hash(root / "encoder.onnx"),
        "encoderInputName": "mel", "encoderOutputName": "hidden",
    }))
    return root


def test_float16_variant_preserves_original_and_external_contract(package, tmp_path):
    before = {path.name: file_hash(path) for path in package.iterdir()}
    output = tmp_path / "variant"
    manifest = export_encoder_variant(package, output, backend="coreml")
    assert manifest == json.loads((output / "variant.json").read_text())
    assert manifest["validationStatus"] == "candidate"
    assert manifest["baseEncoderSha256"] == before["encoder.onnx"]
    assert manifest["encoderSha256"] == file_hash(output / "encoder.onnx")
    model = onnx.load(output / "encoder.onnx")
    assert model.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert model.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert any(initializer.data_type == TensorProto.FLOAT16 for initializer in model.graph.initializer)
    assert before == {path.name: file_hash(path) for path in package.iterdir()}
    with pytest.raises(ValueError, match="new output"):
        export_encoder_variant(package, output, backend="coreml")


def test_rejects_encoder_checksum_mismatch(package, tmp_path):
    path = package / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["encoderSha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    output = tmp_path / "variant"
    with pytest.raises(ValueError, match="checksum mismatch"):
        export_encoder_variant(package, output, backend="coreml")
    assert not output.exists()


def test_training_calibration_requires_verified_float32_mel(tmp_path):
    sample = tmp_path / "mel.npy"
    np.save(sample, np.zeros((1, 80, 3000), dtype=np.float32))
    index = tmp_path / "calibration.json"
    definition = {"split": "train", "samples": [{"file": sample.name, "sha256": file_hash(sample)}]}
    index.write_text(json.dumps(definition))
    reader = TrainingCalibrationReader(index, "mel")
    assert reader.get_next()["mel"].shape == (1, 80, 3000)
    assert reader.get_next() is None
    reader.rewind()
    assert reader.get_next() is not None
    definition["split"] = "validation"
    index.write_text(json.dumps(definition))
    with pytest.raises(ValueError, match="training-only"):
        TrainingCalibrationReader(index, "mel")
