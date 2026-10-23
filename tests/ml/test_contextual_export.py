import json
import shutil

import numpy as np
import onnxruntime as ort
import pytest
import torch

from koumori.ml.contextual_export import create_contextual_contract_fixture, export_contextual_package
from koumori.ml.contextual_model import ContextualTimingModel
from koumori.ml.decoder import make_decoder
from koumori.ml.export import file_hash
from koumori.ml.frontend import make_frontend, save_json


def synthetic_frontend():
    return {"schemaVersion": 1, "algorithm": "whisper-logmel-v1", "sampleRate": 16000,
            "windowSamples": 400, "fftSize": 400, "hopSamples": 160, "frameCenterOffsetSamples": 0,
            "inputSamples": 480000, "inputFrames": 3000, "melBins": 80, "hiddenFrames": 1500,
            "hiddenSize": 768, "encoderStrideSamples": 320, "coreFrames": 1024, "coreHopSamples": 163840,
            "leftContextSamples": 158080, "rightContextSamples": 158080, "contextStartFrame": 494,
            "contextFrames": 512, "padding": "zero_pcm_outside_media", "stftPadding": "reflect",
            "stftCenter": True, "dropLastStftFrame": True, "melLogFloor": 1e-10, "dynamicRange": 8.0,
            "logOffset": 4.0, "logScale": 4.0, "hannWindow": torch.hann_window(400).tolist(),
            "melFilters": np.eye(80, 201, dtype=np.float32).tolist()}


@pytest.fixture(scope="module")
def contract_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("context-export")
    create_contextual_contract_fixture(root, synthetic_frontend())
    return root


def test_v2_export_is_self_contained_with_hashed_encoder_license_and_preserves_fixture_status(contract_fixture):
    package = contract_fixture / "package"
    manifest = json.loads((package / "manifest.json").read_text())
    assert len(list(package.iterdir())) == 7
    assert manifest["schemaVersion"] == 2
    assert manifest["architecture"] == "whisper-small-local-fusion-v1"
    assert manifest["contextInputName"] == "context"
    assert manifest["encoderInputName"] == "mel"
    assert manifest["encoderOutputName"] == "hidden"
    for prefix in ("model", "frontend", "decoder", "encoder", "encoderFrontend", "encoderLicense"):
        assert file_hash(package / manifest[prefix + "File"]) == manifest[prefix + "Sha256"]
    assert manifest["training"]["trained"] is False
    assert manifest["training"]["qualityAcceptance"]["status"] == "not_met"
    assert manifest["onnxMaxAbsoluteError"] < 1e-5


def test_exported_head_uses_semantic_context_and_matches_static_dual_input_shape(contract_fixture):
    session = ort.InferenceSession(str(contract_fixture / "package/model.onnx"), providers=["CPUExecutionProvider"])
    features = np.zeros((1, 82, 2048), dtype=np.float32)
    context = np.zeros((1, 768, 512), dtype=np.float32)
    first = session.run(None, {"features": features, "context": context})[0]
    rng = np.random.default_rng(17)
    second = session.run(None, {"features": features, "context": rng.normal(size=context.shape).astype(np.float32)})[0]
    assert first.shape == (1, 1024, 3, 3)
    assert np.isfinite(first).all() and np.isfinite(second).all()
    assert np.max(np.abs(first - second)) > 1e-4
    reference = json.loads((contract_fixture / "context-reference.json").read_text())
    assert [len(case["chunks"]) for case in reference["cases"]] == [1, 3]
    assert reference["cases"][1]["chunks"][1]["centerStartFrame"] == 1024
    assert all(len(chunk["output"]) == 1024 * 3 * 3 for case in reference["cases"] for chunk in case["chunks"])


@pytest.mark.parametrize("fault", ["missing_license", "encoder_symlink", "encoder_identity", "cache_identity", "examples"])
def test_export_rejects_incomplete_changed_or_incompatible_frozen_resources_before_onnx_export(
        tmp_path, contract_fixture, fault):
    source = tmp_path / "encoder"
    shutil.copytree(contract_fixture / "synthetic-encoder", source)
    training = {"trained": True, "qualityAcceptance": {"status": "not_met"}, "context_identity": {
        "encoder_sha256": file_hash(source / "encoder.onnx"),
        "encoder_frontend_sha256": file_hash(source / "encoder-frontend.json")}}
    info = {"schemaVersion": 1, "license": "MIT", "encoderSha256": file_hash(source / "encoder.onnx"),
            "encoderFrontendSha256": file_hash(source / "encoder-frontend.json"), "inputName": "mel",
            "outputName": "hidden", "inputShape": [1, 80, 3000], "outputShape": [1, 1500, 768], "dtype": "float32"}
    kwargs = {}
    if fault == "missing_license":
        (source / "WHISPER-LICENSE.txt").unlink()
    elif fault == "encoder_symlink":
        (source / "encoder.onnx").unlink()
        (source / "encoder.onnx").symlink_to(contract_fixture / "synthetic-encoder/encoder.onnx")
    elif fault == "encoder_identity":
        info["encoderSha256"] = "0" * 64
    elif fault == "cache_identity":
        training["context_identity"]["encoder_sha256"] = "0" * 64
    else:
        kwargs["example_context"] = np.zeros((1, 768, 512), dtype=np.float64)
    save_json(source / "encoder-info.json", info)
    with pytest.raises(ValueError):
        export_contextual_package(ContextualTimingModel(1, width=2, context_width=2), make_frontend(), make_decoder(),
                                   source, tmp_path / "output", "invalid-fixture", training, model_version="test", **kwargs)
    assert not (tmp_path / "output/manifest.json").exists()
