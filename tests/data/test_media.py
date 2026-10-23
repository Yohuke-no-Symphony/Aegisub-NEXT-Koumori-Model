import json
import shutil
import subprocess

import numpy as np
import pytest

from koumori.data.media import extract_audio, probe_media
from koumori.data.waveform import inspect_wave


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="FFmpeg is required")
def test_audio_pts_preserves_media_zero_and_media_duration(tmp_path):
    source_root = tmp_path / "source"
    source_root.mkdir()
    media = source_root / "pts.mkv"
    subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=16x16:r=25:d=1",
        "-itsoffset", "0.021", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=0.5",
        "-c:v", "ffv1", "-c:a", "pcm_s16le", str(media),
    ], check=True)
    recording = probe_media(media, source_root)
    fields = extract_audio(recording, tmp_path / "workspace")
    assert recording["source_audio_start_seconds"] == pytest.approx(.021)
    assert fields["audio_origin_seconds"] == 0
    target = tmp_path / "workspace" / fields["audio_path"]
    information = inspect_wave(target)
    assert information["encoding"] == 3
    assert fields["audio_sample_format"] == "float32"
    assert fields["audio_contract"] == "pcm-f32le-media-zero-v1"
    with target.open("rb") as stream:
        stream.seek(information["data_offset"])
        samples = np.frombuffer(stream.read(information["data_bytes"]), dtype="<f4")
    assert len(samples) == round(recording["duration_seconds"] * 16000)
    assert np.all(samples[:336] == 0)
    assert np.any(samples[336:1000])
    assert np.all(samples[9000:] == 0)
    stamp = target.with_suffix(".json")
    old = json.loads(stamp.read_text())
    old["source"].pop("audio_contract")
    stamp.write_text(json.dumps(old))
    target.write_bytes(b"outdated integer PCM cache")
    refreshed = extract_audio(recording, tmp_path / "workspace")
    assert inspect_wave(target)["encoding"] == 3
    assert refreshed["audio_sample_format"] == "float32"


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="FFmpeg is required")
def test_float_downmix_matches_native_float_gain_instead_of_integer_normalization(tmp_path):
    source_root = tmp_path / "source"
    source_root.mkdir()
    media = source_root / "stereo.wav"
    subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "aevalsrc=0.8|0.8:s=16000:d=0.1", "-c:a", "pcm_f32le", str(media),
    ], check=True)
    fields = extract_audio(probe_media(media, source_root), tmp_path / "workspace")
    target = tmp_path / "workspace" / fields["audio_path"]
    information = inspect_wave(target)
    with target.open("rb") as stream:
        stream.seek(information["data_offset"])
        samples = np.frombuffer(stream.read(information["data_bytes"]), dtype="<f4")
    assert np.mean(samples) == pytest.approx(.8 * np.sqrt(2), rel=1e-6)
    assert np.max(samples) > 1.0
