import hashlib
import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from koumori.ml.coreml_native_export import _verify_base_encoder, compiled_encoder_digest, export_native_coreml_encoder
from koumori.ml.export import file_hash
from koumori.ml.speech_encoder import CHECKPOINT_SHA256, SOURCE_REVISION, WHISPER_VERSION


def test_compiled_encoder_digest_binds_sorted_relative_paths(tmp_path):
    compiled = tmp_path / "encoder.mlmodelc"
    (compiled / "weights").mkdir(parents=True)
    (compiled / "weights" / "weight.bin").write_bytes(b"weights")
    (compiled / "model.mil").write_bytes(b"model")

    digest, files = compiled_encoder_digest(compiled)
    expected = {
        "model.mil": hashlib.sha256(b"model").hexdigest(),
        "weights/weight.bin": hashlib.sha256(b"weights").hexdigest(),
    }
    contents = "".join(f"{path}\0{checksum}\n" for path, checksum in expected.items())
    assert files == expected
    assert list(files) == sorted(files)
    assert digest == hashlib.sha256(contents.encode("utf-8")).hexdigest()

    (compiled / "weights" / "weight.bin").rename(compiled / "weights" / "renamed.bin")
    assert compiled_encoder_digest(compiled)[0] != digest


def test_compiled_encoder_digest_rejects_symlinks(tmp_path):
    compiled = tmp_path / "encoder.mlmodelc"
    compiled.mkdir()
    weights = tmp_path / "external.bin"
    weights.write_bytes(b"weights")
    (compiled / "weight.bin").symlink_to(weights)
    with pytest.raises(ValueError, match="symbolic links"):
        compiled_encoder_digest(compiled)


def test_native_export_requires_pinned_base_provenance(tmp_path):
    package = tmp_path / "base"
    package.mkdir()
    graph = helper.make_graph(
        [helper.make_node("ReduceMean", ["mel", "axes"], ["mean"], keepdims=1),
         helper.make_node("Expand", ["mean", "shape"], ["hidden"])],
        "encoder", [helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, 80, 3000])],
        [helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, 1500, 768])],
        [numpy_helper.from_array(np.array([1, 2], dtype=np.int64), "axes"),
         numpy_helper.from_array(np.array([1, 1500, 768], dtype=np.int64), "shape")],
    )
    encoder = package / "encoder.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9), encoder)
    manifest = {
        "modelId": "frozen",
        "encoderFile": encoder.name,
        "encoderSha256": file_hash(encoder),
        "encoderInputName": "mel",
        "encoderOutputName": "hidden",
        "encoderSource": {
            "sourceCheckpointSha256": CHECKPOINT_SHA256,
            "sourceRevision": SOURCE_REVISION,
            "sourceVersion": WHISPER_VERSION,
            "encoderSha256": file_hash(encoder),
        },
    }
    path = package / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert _verify_base_encoder(package) == (manifest, path.read_bytes())

    manifest["encoderSource"]["sourceCheckpointSha256"] = "f" * 64
    path.write_text(json.dumps(manifest))
    output = tmp_path / "variant"
    with pytest.raises(ValueError, match="pinned Whisper-small checkpoint"):
        export_native_coreml_encoder(package, tmp_path / "small.pt", output)
    assert not output.exists()
