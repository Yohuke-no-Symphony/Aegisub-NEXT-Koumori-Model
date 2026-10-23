import numpy as np

from koumori.data.fingerprints import (
    FINGERPRINT_HOP_SECONDS,
    overlap_evidence,
    verify_audio_links,
    waveform_correlation,
)


def test_fingerprint_overlap_recovers_offset_for_cut_without_random_false_positive():
    generator = np.random.default_rng(7)
    features = generator.normal(size=(1200, 24)).astype(np.float16)
    hashes = generator.integers(0, 2**32, size=1200, dtype=np.uint32)
    first = (features, hashes)
    second = (features[240:840].copy(), hashes[240:840].copy())
    evidence = overlap_evidence(second, first, 20)
    assert evidence is not None
    assert abs(evidence["offset_seconds"] - 240 * FINGERPRINT_HOP_SECONDS) < 0.01
    different = (generator.normal(size=(600, 24)).astype(np.float16), generator.integers(0, 2**32, size=600, dtype=np.uint32))
    assert overlap_evidence(different, first, 20) is None


def test_pcm_verification_rejects_shared_packaging_without_authored_lines(monkeypatch):
    media = [{"id": "a", "project": "one", "duration_seconds": 100}, {"id": "b", "project": "two", "duration_seconds": 200}]
    link = {"left_recording_id": "a", "right_recording_id": "b", "shorter_match_start_seconds": 10,
            "offset_seconds": 0, "minimum_match_seconds": 20, "matched_windows": 3}
    def forbidden_decode(*args):
        raise AssertionError("Packaging must be rejected before PCM extraction")
    monkeypatch.setattr("koumori.data.fingerprints.pcm_window", forbidden_decode)
    accepted, rejected = verify_audio_links([link], media, {"one": [{"start": 50, "end": 90}]}, 1)
    assert not accepted
    assert rejected[0]["rejection"] == "matching_audio_outside_authored_vocal_intervals"


def test_pcm_correlation_allows_small_alignment_offsets_and_gain_changes():
    samples = np.random.default_rng(9).normal(size=80000).astype(np.float32)
    shifted = np.concatenate([np.zeros(120), samples[:-120]]) * .5
    assert waveform_correlation(samples, shifted) > .99
    assert waveform_correlation(samples, np.random.default_rng(10).normal(size=80000)) < .05
