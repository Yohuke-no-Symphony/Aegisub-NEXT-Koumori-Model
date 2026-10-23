"""No test-source reads, immutable identities and crash-resumable contexts."""

import numpy as np
import pytest
from scipy.io import wavfile

from koumori.ml import context_features as module
from koumori.ml.speech_encoder import file_sha256


def recording(tmp_path):
    path = tmp_path / "audio.wav"
    samples = 163840 * 2 + 1
    wavfile.write(path, 16000, np.zeros(samples, dtype=np.float32))
    return {"id": "train-source", "split": "train", "resolved_audio": str(path),
            "audio_sha256": file_sha256(path), "audio_frame_count": samples,
            "frame_count": (samples + 159) // 160, "segments": []}


def extract(values, root, monkeypatch, *, maximum_cores=None, fill=0.25):
    def encode(encoder, chunks, definition, device):
        return np.full((len(chunks), 768, 512), fill, dtype=np.float32)

    monkeypatch.setattr(module, "encode_context", encode)
    return module.augment_recordings(values, root, object(), {}, encoder_sha256="a" * 64,
                                     encoder_frontend_sha256="b" * 64, batch_size=2,
                                     maximum_cores=maximum_cores)


def test_test_sources_are_filtered_before_any_pcm_is_opened(tmp_path, monkeypatch):
    value = recording(tmp_path)
    forbidden = {"id": "frozen", "split": "test", "resolved_audio": "must-not-open"}
    result = extract([forbidden, value], tmp_path / "contexts", monkeypatch)
    assert len(result) == 1
    assert result[0]["id"] == value["id"]
    assert result[0]["context_shape"] == [3, 768, 512]
    assert np.load(result[0]["context_features_path"]).dtype == np.float32
    assert {key: item for key, item in result[0].items() if not key.startswith("context_")} == value


def test_partial_resume_keeps_verified_completed_cores_and_finishes_atomically(tmp_path, monkeypatch):
    value, root = recording(tmp_path), tmp_path / "contexts"
    assert extract([value], root, monkeypatch, maximum_cores=1, fill=0.25) == []
    result = extract([value], root, monkeypatch, fill=0.75)
    cached = np.load(result[0]["context_features_path"])
    assert np.all(cached[0] == 0.25)
    assert np.all(cached[1:] == 0.75)
    assert not list((root / "features").glob("*.partial.*"))

    def forbidden(*args, **kwargs):
        raise AssertionError("A complete verified payload must not rerun the encoder.")

    monkeypatch.setattr(module, "encode_context", forbidden)
    assert module.augment_recordings([value], root, object(), {}, encoder_sha256="a" * 64,
                                    encoder_frontend_sha256="b" * 64) == result


def test_changed_committed_partial_core_cannot_be_resumed(tmp_path, monkeypatch):
    value, root = recording(tmp_path), tmp_path / "contexts"
    extract([value], root, monkeypatch, maximum_cores=1)
    path = next((root / "features").glob("*.partial.npy"))
    payload = np.load(path, mmap_mode="r+")
    payload[0, 0, 0] = 99
    payload.flush()
    del payload
    with pytest.raises(ValueError, match="committed context"):
        extract([value], root, monkeypatch)


def test_changed_final_payload_fails_digest_verification(tmp_path, monkeypatch):
    value, root = recording(tmp_path), tmp_path / "contexts"
    result = extract([value], root, monkeypatch)
    payload = np.load(result[0]["context_features_path"], mmap_mode="r+")
    payload[0, 0, 0] = 99
    payload.flush()
    del payload
    with pytest.raises(ValueError, match="SHA-256"):
        extract([value], root, monkeypatch)


def test_cache_identity_binds_audio_encoder_frontend_and_frame_extent(tmp_path):
    value = recording(tmp_path)
    identity, _ = module.cache_identity(value, "a" * 64, "b" * 64)
    assert module.cache_identity(value, "c" * 64, "b" * 64)[0] != identity
    assert module.cache_identity(value, "a" * 64, "c" * 64)[0] != identity
    assert module.cache_identity({**value, "audio_sha256": "c" * 64}, "a" * 64, "b" * 64)[0] != identity
    assert module.cache_identity({**value, "frame_count": value["frame_count"] + 1024}, "a" * 64, "b" * 64)[0] != identity
    with pytest.raises(ValueError, match="frozen test"):
        module.cache_identity({**value, "split": "test"}, "a" * 64, "b" * 64)


def test_modified_audio_is_rejected_before_context_generation(tmp_path, monkeypatch):
    value = recording(tmp_path)
    with open(value["resolved_audio"], "ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="PCM SHA-256"):
        extract([value], tmp_path / "contexts", monkeypatch)
