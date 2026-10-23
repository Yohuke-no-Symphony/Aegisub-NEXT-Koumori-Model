"""Frozen head caches preserve parent numerics, corpus identity and atomic reuse."""

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper
from torch.nn import functional as F

from koumori.ml import end_head_cache as module
from koumori.ml.context_features import CONTEXT_CONTRACT, cache_identity
from koumori.ml.contextual_model import ARCHITECTURE, ContextualTimingModel
from koumori.ml.decoder import make_decoder
from koumori.ml.frontend import context_window, make_frontend, normalize, save_json


def old_forward(model, features, context):
    acoustic = model.local.blocks(F.relu(model.local.projection(features)))[:, :, 512:1536]
    baseline = model.local.output(acoustic)
    semantic = model.context_norm(context.transpose(1, 2)).transpose(1, 2)
    semantic = model.context_blocks(F.relu(model.context_projection(semantic)))
    semantic = torch.repeat_interleave(semantic, 2, dim=2)
    fused = F.relu(model.fusion_projection(torch.cat((acoustic, semantic), dim=1)))
    correction = model.correction(model.fusion_blocks(fused))
    return (baseline + correction).reshape(features.shape[0], model.slots, 3, 1024)


def setup_inputs(tmp_path):
    prepared, context, parent, output = (tmp_path / name for name in ("prepared", "context", "parent", "output"))
    prepared.mkdir()
    parent.mkdir()
    encoder = context / "encoder-package"
    encoder.mkdir(parents=True)
    (encoder / "encoder.onnx").write_bytes(b"fixed synthetic encoder")
    save_json(encoder / "encoder-frontend.json", {"schemaVersion": 1})
    frontend = make_frontend()
    save_json(prepared / "frontend.json", frontend)
    rng = np.random.default_rng(17)
    originals, augmented = [], []
    for split in ("train", "validation", "test"):
        frames = 1073
        features = prepared / (split + ".npy")
        hidden = context / (split + ".npy")
        record = {"id": split, "split": split, "source_group_id": split, "frame_count": frames,
                  "features_path": str(features), "audio_frame_count": frames * 160, "audio_sha256": "a" * 64,
                  "duration_seconds": frames / 100, "capacity": 2, "domain": "speech",
                  "known_ranges": [{"start": 0.3, "end": 10.5}],
                  "segments": [{"id": split + "-sentence", "start": 0.31, "end": 10.4,
                                "slot": 0, "domain": "speech", "label_quality": "checked_gold"}]}
        originals.append(record)
        if split == "test":
            continue
        np.save(features, rng.normal(0, 0.1, size=(frames, 82)).astype(np.float32))
        np.save(hidden, rng.normal(0, 0.1, size=(2, 768, 512)).astype(np.float32))
        key, identity = cache_identity(record, module.file_hash(encoder / "encoder.onnx"),
                                       module.file_hash(encoder / "encoder-frontend.json"))
        augmented.append({**record, "context_features_path": str(hidden),
                          "context_features_sha256": module.file_hash(hidden), "context_shape": [2, 768, 512],
                          "context_dtype": "float32", "context_identity": identity, "context_cache_key": key})
    save_json(prepared / "corpus.json", {"recordings": originals})
    context_identity = {"prepared_corpus_sha256": module.file_hash(prepared / "corpus.json"),
                        "frontend_sha256": module.file_hash(prepared / "frontend.json"),
                        "encoder_sha256": module.file_hash(encoder / "encoder.onnx"),
                        "encoder_frontend_sha256": module.file_hash(encoder / "encoder-frontend.json")}
    save_json(context / "corpus.json", {"complete": True, "context_contract": CONTEXT_CONTRACT,
                                        **context_identity, "recordings": augmented})
    with torch.random.fork_rng():
        torch.manual_seed(29)
        model = ContextualTimingModel(slots=3, width=2, context_width=4).eval()
        with torch.no_grad():
            model.correction.weight.normal_(std=0.1)
            model.correction.bias.normal_(std=0.1)
    initializers = [numpy_helper.from_array(value.detach().numpy().copy(), "model." + key)
                    for key, value in model.state_dict().items()]
    graph = helper.make_graph([], "head-cache-parent", [
        helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 82, 2048]),
        helper.make_tensor_value_info("context", TensorProto.FLOAT, [1, 768, 512])], [
        helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 1024, 3, 3])], initializers)
    onnx.save_model(helper.make_model(graph), parent / "model.onnx")
    (parent / "frontend.json").write_bytes((prepared / "frontend.json").read_bytes())
    save_json(parent / "decoder.json", make_decoder())
    for filename in ("encoder.onnx", "encoder-frontend.json"):
        (parent / filename).write_bytes((encoder / filename).read_bytes())
    (parent / "WHISPER-LICENSE.txt").write_text("Synthetic MIT fixture")
    manifest = {"schemaVersion": 2, "architecture": ARCHITECTURE, "modelId": "synthetic-fusion-parent",
                "slots": 3, "inputName": "features", "contextInputName": "context", "outputName": "probabilities",
                "encoderInputName": "mel", "encoderOutputName": "hidden", "inputFrames": 2048,
                "outputFrames": 1024, "contextFrames": 512, "featureCount": 82, "sampleRate": 16000,
                "channels": ["coverage", "start", "end"],
                "training": {"trained": True, "corpus_sha256": context_identity["prepared_corpus_sha256"],
                             "frontend_sha256": context_identity["frontend_sha256"], "context_identity": context_identity}}
    for prefix, filename in (("model", "model.onnx"), ("frontend", "frontend.json"), ("decoder", "decoder.json"),
                             ("encoder", "encoder.onnx"), ("encoderFrontend", "encoder-frontend.json"),
                             ("encoderLicense", "WHISPER-LICENSE.txt")):
        manifest[prefix + "File"] = filename
        manifest[prefix + "Sha256"] = module.file_hash(parent / filename)
    save_json(parent / "manifest.json", manifest)
    return prepared, context, parent, output, augmented, frontend, model


def prepare(inputs):
    return module.prepare_end_head_cache(*inputs[:4])


def test_encode_refactor_preserves_parameter_names_and_original_forward_exactly():
    torch.manual_seed(43)
    model = ContextualTimingModel(slots=3, width=4, context_width=4).eval()
    with torch.no_grad():
        model.correction.weight.normal_(std=0.1)
    keys = set(model.state_dict())
    features = torch.randn(2, 82, 2048)
    context = torch.randn(2, 768, 512)
    with torch.inference_mode():
        expected = old_forward(model, features, context)
        acoustic, fused = model.encode(features, context)
        actual = model(features, context)
        assert acoustic.shape == (2, 3, 3, 1024)
        assert fused.shape == (2, 4, 1024)
        assert torch.equal(actual, expected)
        assert torch.equal(acoustic + model.correction(fused).reshape_as(acoustic), expected)
    assert set(model.state_dict()) == keys


def test_caches_only_train_validation_with_exact_frozen_parent_reconstruction(tmp_path, monkeypatch):
    inputs = setup_inputs(tmp_path)
    originals, frontend, model = inputs[4:]
    accessed = []
    load = np.load

    def guarded_load(path, *args, **kwargs):
        accessed.append(str(path))
        assert Path(path).name != "test.npy"
        return load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", guarded_load)
    result = prepare(inputs)
    assert result["complete"] is True
    assert result["frozen_test_read"] is False
    assert result["slots"] == 3
    assert result["local_width"] == 2
    assert result["context_width"] == 4
    assert {record["split"] for record in result["recordings"]} == {"train", "validation"}
    with np.load(result["parent_state_path"], allow_pickle=False) as state:
        assert set(state.files) == model.state_dict().keys()
        for key, value in model.state_dict().items():
            np.testing.assert_array_equal(state[key], value.detach().numpy())
    assert module.file_hash(Path(result["parent_state_path"])) == result["parent_state_sha256"]
    assert module.file_hash(inputs[3] / "configuration.json") == result["configuration_sha256"]
    for original, record in zip(originals, result["recordings"], strict=True):
        assert {key: value for key, value in record.items() if not key.startswith("end_cache_")} == original
        assert record["end_cache_fused_shape"] == [2, 4, 1024]
        assert record["end_cache_acoustic_shape"] == record["end_cache_parent_shape"] == [2, 3, 3, 1024]
        raw = np.load(record["features_path"], allow_pickle=False)
        contexts = np.load(record["context_features_path"], allow_pickle=False)
        fused = np.load(record["end_cache_fused_path"], allow_pickle=False)
        acoustic = np.load(record["end_cache_acoustic_path"], allow_pickle=False)
        parent = np.load(record["end_cache_parent_path"], allow_pickle=False)
        assert fused.dtype == acoustic.dtype == parent.dtype == np.float32
        for core, begin in enumerate(range(0, len(raw), 1024)):
            left, right = max(0, begin - 512), min(len(raw), begin + 1536)
            local = context_window(normalize(raw[left:right], frontend), begin - left, frontend)
            with torch.inference_mode():
                expected = model(torch.from_numpy(local[None]), torch.from_numpy(contexts[core:core + 1]))
                reconstructed = (torch.from_numpy(acoustic[core:core + 1])
                                 + model.correction(torch.from_numpy(fused[core:core + 1])).reshape(1, 3, 3, 1024))
            np.testing.assert_array_equal(parent[core], expected.numpy()[0])
            np.testing.assert_array_equal(reconstructed.numpy()[0], expected.numpy()[0])
        for name in module.PAYLOAD_NAMES:
            assert module.file_hash(Path(record[f"end_cache_{name}_path"])) == record[f"end_cache_{name}_sha256"]
        assert module.file_hash(Path(record["end_cache_metadata_path"])) == record["end_cache_metadata_sha256"]
    assert accessed


def test_completed_cache_reuse_never_reextracts_or_rewrites_payloads_and_metadata(tmp_path, monkeypatch):
    inputs = setup_inputs(tmp_path)
    first = prepare(inputs)
    paths = [path for path in inputs[3].rglob("*") if path.is_file()]
    before = {str(path): (path.stat().st_ino, path.stat().st_mtime_ns, module.file_hash(path)) for path in paths}

    def forbidden(*args, **kwargs):
        raise AssertionError("A verified complete frozen cache must not rerun encode.")

    monkeypatch.setattr(ContextualTimingModel, "encode", forbidden)
    assert prepare(inputs) == first
    after = {str(path): (path.stat().st_ino, path.stat().st_mtime_ns, module.file_hash(path)) for path in paths}
    assert after == before


@pytest.mark.parametrize("name", ["fused", "acoustic", "parent", "parent_state"])
def test_modified_committed_payloads_are_rejected_without_overwrite(tmp_path, name):
    inputs = setup_inputs(tmp_path)
    result = prepare(inputs)
    if name == "parent_state":
        path = Path(result["parent_state_path"])
        path.write_bytes(path.read_bytes() + b"changed")
    else:
        path = Path(result["recordings"][0][f"end_cache_{name}_path"])
        values = np.load(path, mmap_mode="r+", allow_pickle=False)
        values.flat[0] += 1
        values.flush()
        del values
    before = path.read_bytes()
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(inputs)
    assert path.read_bytes() == before


@pytest.mark.parametrize("filename", ["configuration.json", "corpus.json", "recordings/train/metadata.json"])
def test_committed_metadata_tampering_is_rejected(tmp_path, filename):
    inputs = setup_inputs(tmp_path)
    prepare(inputs)
    path = inputs[3] / filename
    document = json.loads(path.read_text())
    document["tampered"] = True
    save_json(path, document)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="identity|metadata"):
        prepare(inputs)
    assert path.read_bytes() == before


def test_input_hash_change_invalidates_existing_cache_before_reextraction(tmp_path):
    inputs = setup_inputs(tmp_path)
    prepare(inputs)
    path = Path(inputs[4][0]["features_path"])
    values = np.load(path, mmap_mode="r+", allow_pickle=False)
    values[0, 0] += 1
    values.flush()
    del values
    with pytest.raises(ValueError, match="configuration identity"):
        prepare(inputs)


def test_interrupted_recording_is_rebuilt_but_already_committed_recording_is_reused(tmp_path, monkeypatch):
    inputs = setup_inputs(tmp_path)
    original = module._extract_record
    calls = []

    def interrupt(model, record, frontend, directory, shapes, device):
        calls.append(record["id"])
        if record["id"] == "validation":
            (directory / ".fused.npy.partial").write_bytes(b"unfinished extraction")
            raise RuntimeError("simulated interruption")
        return original(model, record, frontend, directory, shapes, device)

    monkeypatch.setattr(module, "_extract_record", interrupt)
    with pytest.raises(RuntimeError, match="simulated"):
        prepare(inputs)
    assert not (inputs[3] / "corpus.json").exists()
    committed = inputs[3] / "recordings/train/metadata.json"
    committed_state = (committed.stat().st_ino, committed.stat().st_mtime_ns, module.file_hash(committed))

    def resume(model, record, *args):
        assert record["id"] == "validation"
        return original(model, record, *args)

    monkeypatch.setattr(module, "_extract_record", resume)
    result = prepare(inputs)
    assert result["complete"] is True
    assert (committed.stat().st_ino, committed.stat().st_mtime_ns, module.file_hash(committed)) == committed_state
    assert not list((inputs[3] / "recordings").rglob("*.partial"))


def test_unknown_directories_and_symbolic_links_are_preserved_and_rejected(tmp_path):
    inputs = setup_inputs(tmp_path)
    output = inputs[3]
    output.mkdir()
    unknown = output / "unrelated.txt"
    unknown.write_text("keep")
    with pytest.raises(ValueError, match="Unknown"):
        prepare(inputs)
    assert unknown.read_text() == "keep"
    unknown.unlink()
    output.rmdir()
    prepare(inputs)
    payload = output / "recordings/train/fused.npy"
    external = tmp_path / "external.npy"
    payload.rename(external)
    payload.symlink_to(external)
    with pytest.raises(ValueError, match="unsafe"):
        prepare(inputs)
    assert external.is_file()


def test_missing_committed_payload_or_parent_state_cannot_be_silently_regenerated(tmp_path):
    inputs = setup_inputs(tmp_path)
    result = prepare(inputs)
    Path(result["parent_state_path"]).unlink()
    with pytest.raises(ValueError, match="missing its parent state"):
        prepare(inputs)


def test_extraction_model_is_fully_frozen_and_evaluating(tmp_path, monkeypatch):
    inputs = setup_inputs(tmp_path)
    original = ContextualTimingModel.encode

    def checked(model, features, context):
        assert not model.training
        assert not any(block.training for block in model.modules())
        assert not any(parameter.requires_grad for parameter in model.parameters())
        assert not torch.is_grad_enabled()
        return original(model, features, context)

    monkeypatch.setattr(ContextualTimingModel, "encode", checked)
    prepare(inputs)


def test_source_parent_change_during_extraction_prevents_corpus_publication(tmp_path, monkeypatch):
    inputs = setup_inputs(tmp_path)
    original = module._extract_record

    def change_parent(*args):
        result = original(*args)
        (inputs[2] / "manifest.json").write_bytes((inputs[2] / "manifest.json").read_bytes() + b" ")
        return result

    monkeypatch.setattr(module, "_extract_record", change_parent)
    with pytest.raises(ValueError, match="changed during extraction"):
        prepare(inputs)
    assert not (inputs[3] / "corpus.json").exists()
