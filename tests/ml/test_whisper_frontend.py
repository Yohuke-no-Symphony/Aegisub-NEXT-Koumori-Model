"""Canonical Whisper DSP and absolute 10ms/20ms alignment."""

import copy

import numpy as np
import pytest
import torch

from koumori.ml.whisper_frontend import (
    CHUNK_SAMPLES,
    canonical_chunk,
    extract_log_mel,
    make_encoder_frontend,
    select_context,
    validate_encoder_frontend,
)


def test_canonical_cores_pad_media_and_preserve_absolute_sample_alignment():
    audio = np.arange(600000, dtype=np.float32)
    first = canonical_chunk(audio, 0)
    second = canonical_chunk(audio, 1024)
    assert first.shape == (480000,)
    assert np.all(first[:158080] == 0)
    np.testing.assert_array_equal(first[158080:], audio[:321920])
    np.testing.assert_array_equal(second, audio[5760:485760])
    last = canonical_chunk(audio, 4096)
    assert np.all(last[600000 - (4096 * 160 - 158080):] == 0)
    with pytest.raises(ValueError, match="1024"):
        canonical_chunk(audio, 1)


def test_frontend_matches_pinned_official_implementation_and_clips_batches_independently():
    whisper_audio = pytest.importorskip("whisper.audio")
    definition = make_encoder_frontend()
    rng = np.random.default_rng(1729)
    audio = rng.normal(0, 0.01, CHUNK_SAMPLES).astype(np.float32)
    audio[0], audio[-1] = 0.8, -0.7
    batch = np.stack((audio, audio * 0.0001, np.zeros_like(audio)))
    actual = extract_log_mel(batch, definition)
    assert actual.shape == (3, 80, 3000)
    for index, chunk in enumerate(batch):
        expected = whisper_audio.log_mel_spectrogram(torch.from_numpy(chunk))
        torch.testing.assert_close(actual[index], expected, atol=1e-6, rtol=1e-6)


def test_definition_serializes_explicit_coefficients_and_rejects_contract_drift():
    pytest.importorskip("whisper")
    definition = make_encoder_frontend()
    assert np.asarray(definition["melFilters"]).shape == (80, 201)
    assert len(definition["hannWindow"]) == 400
    changed = copy.deepcopy(definition)
    changed["contextStartFrame"] = 493
    with pytest.raises(ValueError, match="alignment"):
        validate_encoder_frontend(changed)
    changed = copy.deepcopy(definition)
    changed["melFilters"][0][0] = float("nan")
    with pytest.raises(ValueError, match="filterbank"):
        validate_encoder_frontend(changed)


def test_context_slice_retains_exact_core_indices_without_interpolation():
    hidden = np.broadcast_to(np.arange(1500, dtype=np.float32)[None, :, None], (2, 1500, 768))
    result = select_context(hidden)
    assert result.shape == (2, 768, 512)
    np.testing.assert_array_equal(result[1, 767], np.arange(494, 1006, dtype=np.float32))
    assert result.flags.c_contiguous


def test_nonfinite_pcm_and_wrong_hidden_shapes_fail_explicitly():
    audio = np.zeros(100, dtype=np.float32)
    audio[10] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        canonical_chunk(audio, 0)
    with pytest.raises(ValueError, match="hidden"):
        select_context(np.zeros((1, 1499, 768), dtype=np.float32))
