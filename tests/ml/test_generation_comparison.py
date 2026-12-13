"""Cross-version prediction is independent of label loading and shares identical PCM and encoders."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from koumori.ml import generation_comparison as compare
from koumori.ml.decoder import make_decoder
from koumori.ml.frontend import make_frontend, save_json
from koumori.ml.generation_scoring import _boundary_change


def _package(directory, schema):
    directory.mkdir()
    manifest = {"schemaVersion": schema, "modelId": f"test-{schema}", "inputName": "features", "outputName": "probabilities",
                "inputFrames": 2048, "contextFrames": 512, "outputFrames": 1024, "slots": 2, "featureCount": 82,
                "sampleRate": 16000, "channels": ["coverage", "start", "end"]}
    files = {"model": "model.onnx", "frontend": "frontend.json", "decoder": "decoder.json"}
    save_json(directory / "frontend.json", make_frontend())
    save_json(directory / "decoder.json", make_decoder())
    if schema > 1:
        manifest.update(encoderInputName="mel", encoderOutputName="hidden", contextInputName="context",
                        architecture="whisper-small-generation-snap-v1" if schema == 3 else "whisper-small-local-fusion-v1")
        files.update(encoder="encoder.onnx", encoderFrontend="encoder-frontend.json", encoderLicense="WHISPER-LICENSE.txt")
        save_json(directory / "encoder-frontend.json", {})
    if schema == 3:
        files["snapModel"] = "snap-model.onnx"
    for key, name in files.items():
        path = directory / name
        if not path.exists():
            path.write_bytes(key.encode())
        manifest[key + "File"] = name
        manifest[key + "Sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    save_json(directory / "manifest.json", manifest)
    return directory


def _audio(directory):
    path = directory / "test.f32"
    np.zeros(16000 * 12 + 37, dtype="<f4").tofile(path)
    return path


def test_freeze_validates_every_payload_including_snap(tmp_path):
    package = _package(tmp_path / "v3", 3)
    (package / "snap-model.onnx").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="hash mismatch"):
        compare.freeze_predictions([package], [_audio(tmp_path)], tmp_path / "out")


def test_freeze_rejects_in_place_output(tmp_path):
    package = _package(tmp_path / "v1", 1)
    with pytest.raises(ValueError, match="package"):
        compare.freeze_predictions([package], [_audio(tmp_path)], package / "result")
    assert not (package / "result").exists()


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    packages = [_package(tmp_path / f"v{schema}", schema) for schema in (1, 2, 3)]
    audio = _audio(tmp_path)
    output = tmp_path / "output"
    calls = []

    class Head:
        def run(self, names, feed):
            calls.append("head-with-context" if "context" in feed else "head")
            values = np.zeros((1, 1024, 2, 3), dtype=np.float32)
            values[0, 20:90, 0, 0] = .8
            return [values]

    monkeypatch.setattr(compare, "_session", lambda *args: Head())
    monkeypatch.setattr(compare, "validate_encoder_frontend", lambda value: None)
    monkeypatch.setattr(compare, "encode_context", lambda *args: calls.append("encoder") or np.zeros((1, 768, 512)))
    compare.freeze_predictions(packages, [audio, audio], output)
    return output, calls


def test_repeated_pcm_and_encoder_are_shared_without_snap_inference(frozen):
    output, calls = frozen
    report = json.loads((output / "frozen.json").read_bytes())
    assert [item["schema"] for item in report["models"]] == [1, 2, 3]
    assert len(report["recordings"]) == 2
    assert report["recordings"][0] == report["recordings"][1]
    assert calls.count("encoder") == 2 and calls.count("head") == 2 and calls.count("head-with-context") == 4
    first = report["recordings"][0]
    assert first["samples"] == 192037
    for result in first["predictions"]:
        assert len(result["default"]) == 2
        assert np.load(output / result["probabilities"], allow_pickle=False).shape == (1201, 2, 3)
    assert not (output / "report.json").exists()


def _reference(directory):
    path = directory / "reference.json"
    save_json(path, [{"start": .2, "end": .9}, {"start": 10.1, "end": 11.14}])
    return path


def test_references_score_only_after_freezing_and_retain_row_diagnostics(frozen, tmp_path):
    output, _ = frozen
    ref = _reference(tmp_path)
    ref2 = tmp_path / "short.json"
    save_json(ref2, [{"start": .2, "end": .9}])
    result = compare.score_predictions(output, [ref, ref2])
    assert result["model_count"] == 3 and result["reference_count"] == 2
    report = json.loads((output / "report.json").read_bytes())
    original, short = [item["predictions"][0]["default"] for item in report["recordings"]]
    assert original["metrics"]["both_250ms"] == 1
    assert original["metrics"]["f1_50ms"] == .5
    assert original["lines"][0]["start_error_ms"] == pytest.approx(0)
    assert original["lines"][1]["start_error_ms"] == pytest.approx(340)
    assert "start_evidence_missing" in original["lines"][1]["reasons"]
    assert short["metrics"]["f1_50ms"] == 1
    assert short["metrics"]["predicted_count"] == 2
    assert short["metrics"]["window_count"] == 1
    assert "test-3" in (output / "report.html").read_text()
    with pytest.raises(FileExistsError):
        compare.score_predictions(output, [ref, ref2])


@pytest.mark.parametrize("file", ["frozen.json", "probabilities"])
def test_scoring_will_not_accept_altered_predictions(frozen, tmp_path, file):
    output, _ = frozen
    ref = _reference(tmp_path)
    path = next(output.glob("*.npy")) if file == "probabilities" else output / file
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="hash"):
        compare.score_predictions(output, [ref, ref])
    assert not (output / "report.json").exists()


def test_reference_must_match_pcm_and_count(frozen, tmp_path):
    output, _ = frozen
    ref = _reference(tmp_path)
    with pytest.raises(ValueError, match="reference"):
        compare.score_predictions(output, [ref])
    save_json(ref, [{"start": 3, "end": 13}])
    with pytest.raises(ValueError, match="duration"):
        compare.score_predictions(output, [ref, ref])


def test_no_predictions_reports_misses_and_unpaired_predictions_separately(frozen, tmp_path):
    output, _ = frozen
    ref = tmp_path / "silence.json"
    save_json(ref, [{"start": 4, "end": 6}])
    compare.score_predictions(output, [ref, ref])
    report = json.loads((output / "report.json").read_bytes())
    trial = report["recordings"][0]["predictions"][2]["local"]
    assert trial["metrics"]["uncovered"] == [0]
    assert trial["metrics"]["window_count"] == trial["metrics"]["f1_50ms"] == 0
    assert trial["lines"][0]["start_error_ms"] is None
    assert "uncovered" in trial["lines"][0]["reasons"]


def _replace_json(package, key, change):
    path = package / f"{key}.json"
    value = json.loads(path.read_bytes())
    change(value)
    save_json(path, value)
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest[key + "Sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    save_json(manifest_path, manifest)


@pytest.mark.parametrize(("key", "change"), [
    ("frontend", lambda f: f.update(normalizationStd=[0.] * 82)),
    ("frontend", lambda f: f.update(frameCenterOffsetSamples=80)),
    ("decoder", lambda d: d["profiles"]["default"].update(endThreshold=1.1)),
    ("decoder", lambda d: d["profiles"]["default"].update(minDurationFrames=0)),
])
def test_bad_frontend_or_profile_never_launches_ort(tmp_path, monkeypatch, key, change):
    package = _package(tmp_path / "v1", 1)
    _replace_json(package, key, change)
    monkeypatch.setattr(compare, "_session", lambda *args: pytest.fail("Opened an invalid graph."))
    with pytest.raises(ValueError):
        compare.freeze_predictions([package], [_audio(tmp_path)], tmp_path / "output")


def test_context_cache_mode_validates_encoder_without_loading_an_encoder_session(tmp_path, monkeypatch):
    package = _package(tmp_path / "v3", 3)
    calls = []
    monkeypatch.setattr(compare, "validate_encoder_frontend", lambda value: None)
    monkeypatch.setattr(compare, "_session", lambda graph, *args: calls.append(graph))
    model = compare._Generator(package, None)
    assert calls == [b"model"]
    assert model.encoder_key[0] == hashlib.sha256(b"encoder").hexdigest()
    (package / "encoder.onnx").write_bytes(b"modified")
    with pytest.raises(ValueError, match="hash mismatch"):
        compare._Generator(package, None)


def test_real_onnx_generation_from_float_wav_and_f32_match(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "contract-v1"
    pcm = tmp_path / "copy.f32"
    compare.read_audio(fixture / "pcm.wav").astype("<f4").tofile(pcm)
    output = tmp_path / "out"
    ref = tmp_path / "ref.json"
    save_json(ref, [{"start": .1, "end": .6}])
    summary = compare.compare_generation([fixture / "package"], [pcm, fixture / "pcm.wav"], [ref, ref], output)
    assert summary["distinct_pcm_count"] == 1
    assert summary["models"][0]["default"]["macro_f1_50ms"] is None
    first, second = json.loads((output / "frozen.json").read_bytes())["recordings"]
    assert first["predictions"] == second["predictions"]
    assert first["predictions"][0]["default"]

@pytest.mark.parametrize(("before", "after", "result"), [
    ((None, None), (120, 35), "recovered"),
    ((10, 90), (None, None), "lost"),
    ((15, -90), (-5, -12), "improved"),
    ((51, 30), (10, -95), "regressed"),
    ((None, None), (None, None), "unchanged"),
    ((34, 30), (-34, -30), "unchanged"),
])
def test_per_line_quality_change_is_based_on_absolute_boundary_error(before, after, result):
    def line(pair):
        return {"start_error_ms": pair[0], "end_error_ms": pair[1]}

    assert _boundary_change(line(before), line(after)) == result
