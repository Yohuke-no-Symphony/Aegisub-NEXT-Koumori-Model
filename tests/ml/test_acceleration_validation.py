import pytest

from koumori.ml.acceleration_validation import _verify_variant_files
from koumori.ml.coreml_native_export import compiled_encoder_digest
from koumori.ml.export import file_hash


def test_native_validation_verifies_files_and_root_digest(tmp_path):
    compiled = tmp_path / "encoder.mlmodelc"
    compiled.mkdir()
    model = compiled / "model.mil"
    model.write_bytes(b"model")
    digest, files = compiled_encoder_digest(compiled)
    identity = {"backend": "coreml-native", "encoderSha256": digest, "files": files}
    _verify_variant_files(compiled, identity)

    with pytest.raises(ValueError, match="checksum mismatch"):
        _verify_variant_files(compiled, {**identity, "encoderSha256": "0" * 64})

    unexpected_file = compiled / "extra.bin"
    unexpected_file.write_bytes(b"extra")
    with pytest.raises(ValueError, match="files do not match"):
        _verify_variant_files(compiled, identity)
    unexpected_file.unlink()

    model.write_bytes(b"different model")
    with pytest.raises(ValueError, match="files do not match"):
        _verify_variant_files(compiled, identity)


def test_onnx_validation_retains_regular_file_digest(tmp_path):
    model = tmp_path / "encoder.onnx"
    model.write_bytes(b"onnx")
    identity = {"backend": "coreml", "encoderSha256": file_hash(model)}
    _verify_variant_files(model, identity)
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        _verify_variant_files(model, identity)
