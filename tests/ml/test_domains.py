"""Mixed-source domain reporting uses trusted labels without oracle profile switching."""

from copy import deepcopy

from koumori.ml.data import assign_slots, make_targets
from koumori.ml.decoder import make_decoder
from koumori.ml.domains import domain_at, domain_regions, evaluation_views
from koumori.ml.evaluate import evaluate_recordings


def test_mixed_domain_overlap_keeps_original_labels_and_long_silence_unknown():
    recording = {"domain": "unknown", "known_ranges": [{"start": 0, "end": 30}], "segments": [
        {"start": 1, "end": 2, "domain": "speech"},
        {"start": 1.5, "end": 2.5, "domain": "singing"},
        {"start": 4, "end": 5, "domain": "speech"},
        {"start": 5.8, "end": 6.8, "domain": "speech"},
        {"start": 20, "end": 22, "domain": "singing"}]}
    original = deepcopy(recording)
    regions = domain_regions(recording)
    assert recording == original
    assert domain_at(regions, 1.7) == "mixed"
    assert domain_at(regions, 5.4) == "speech"
    assert domain_at(regions, 10) == "unknown"
    assert domain_at(regions, 21) == "singing"
    views = evaluation_views(recording, recording["segments"])
    assert len(views["mixed"][0]) == 2
    assert len(views["singing"][0]) == 1
    assert sum(len(view[0]) for view in views.values()) == 5


def test_deployed_evaluation_always_uses_default_profile(monkeypatch):
    segments, _ = assign_slots([{"start": 0.5, "end": 1.5, "domain": "speech"},
                                {"start": 3, "end": 4, "domain": "singing"}])
    recording = {"id": "mixed", "source_group_id": "group", "domain": "unknown",
                 "duration_seconds": 5, "known_ranges": [{"start": 0, "end": 5}], "segments": segments}
    target, _ = make_targets(segments, recording["known_ranges"], 0, 500, 3)
    probabilities = target[:, :, :500].transpose(2, 0, 1)
    monkeypatch.setattr("koumori.ml.evaluate.predict_recording", lambda *args: probabilities)
    decoder = make_decoder()
    decoder["profiles"]["speech"]["coverageThreshold"] = 2
    decoder["profiles"]["singing"]["coverageThreshold"] = 2
    report = evaluate_recordings(None, [recording], {}, decoder, "cpu")
    assert report["deployment_profile"] == "default"
    assert report["recordings"][0]["metrics"]["matches_50ms"] == 2
    assert report["domains"]["speech"]["macro_f1_50ms"] == 1
    assert report["domains"]["singing"]["macro_f1_50ms"] == 1
