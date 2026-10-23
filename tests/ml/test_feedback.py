import copy
import json

import numpy as np
import pytest

from koumori.ml.data import make_targets
from koumori.ml.decoder import make_decoder
from koumori.ml.feedback import feedback_report, load_feedback_spec


def fixture_feedback(tmp_path, segments=None):
    segments = segments or [{"id": "whole", "start": 1.0, "end": 3.0, "slot": 0}]
    segments = [{**segment, "label_quality": "checked_gold"} for segment in segments]
    recording = {"id": "recording", "split": "train", "source_group_id": "source", "frame_count": 400,
                 "duration_seconds": 4.0, "known_ranges": [{"start": 0, "end": 4}], "segments": segments}
    def reference(segment_id):
        return {"recording_id": "recording", "segment_id": segment_id}

    value = {"schema_version": 1, "purpose": "reviewed_training_feedback", "corpus_sha256": "corpus",
             "segments": [reference(segment["id"]) for segment in segments],
             "acceptance": {"whole_sentence_segments": [reference(segments[0]["id"])],
                            "snap_segments": [reference(segments[0]["id"])], "distinct_sentence_pairs": []}}
    path = tmp_path / "feedback.json"
    path.write_text(json.dumps(value))
    return recording, value, path


def probabilities(recording):
    targets, _ = make_targets(recording["segments"], recording["known_ranges"], 0, 400, 2)
    return targets[:, :, :400].transpose(2, 0, 1).copy()


def test_complete_sentence_and_true_edges_pass_as_training_feedback_only(tmp_path):
    recording, _, path = fixture_feedback(tmp_path)
    spec, identity = load_feedback_spec(path, {"recordings": [recording]}, "corpus")
    report = feedback_report([(recording, probabilities(recording))], make_decoder(), spec)
    assert report["passed"] is True
    assert report["independent_generalization_evidence"] is False
    assert identity["recording_ids"] == ["recording"]
    assert report["whole_sentences"][0]["matched"] == [1.0, 3.0]


def test_fragmentation_is_rejected_even_when_both_true_edges_remain_available(tmp_path):
    recording, _, path = fixture_feedback(tmp_path)
    spec, _ = load_feedback_spec(path, {"recordings": [recording]}, "corpus")
    output = probabilities(recording)
    output[200, 0, 1:] = 0.9
    report = feedback_report([(recording, output)], make_decoder(), spec)
    assert report["passed"] is False
    assert report["whole_sentences"][0]["passed"] is False
    assert report["snaps"][0]["start"]["true_edge_detected"] is True
    assert report["snaps"][0]["end"]["true_edge_detected"] is True


def test_false_raw_snap_cannot_hide_below_generation_threshold(tmp_path):
    recording, _, path = fixture_feedback(tmp_path)
    spec, _ = load_feedback_spec(path, {"recordings": [recording]}, "corpus")
    output = probabilities(recording)
    output[200, 0, 1:] = 0.45
    decoder = make_decoder()
    decoder["profiles"]["default"].update(snapStartThreshold=0.4, snapEndThreshold=0.4)
    report = feedback_report([(recording, output)], decoder, spec)
    assert report["whole_sentences"][0]["passed"] is True
    assert report["snaps"][0]["start"]["false_internal_candidates"] == [2.0]
    assert report["passed"] is False


def test_genuine_overlapping_speaker_edges_are_not_reported_as_false_internal_snaps(tmp_path):
    recording, _, path = fixture_feedback(tmp_path, [
        {"id": "whole", "start": 1.0, "end": 3.0, "slot": 0},
        {"id": "overlap", "start": 1.5, "end": 1.8, "slot": 1}])
    spec, _ = load_feedback_spec(path, {"recordings": [recording]}, "corpus")
    report = feedback_report([(recording, probabilities(recording))], make_decoder(), spec)
    assert report["passed"] is True
    assert report["snaps"][0]["start"]["false_internal_candidates"] == []


def test_adjacent_sentence_pair_cannot_be_merged_even_if_endpoint_accuracy_is_imperfect(tmp_path):
    recording, value, path = fixture_feedback(tmp_path, [
        {"id": "first", "start": 1.0, "end": 2.0, "slot": 0},
        {"id": "second", "start": 2.0, "end": 3.0, "slot": 0}])
    value["acceptance"] = {"whole_sentence_segments": [], "snap_segments": [], "distinct_sentence_pairs": [
        {"recording_id": "recording", "first_segment_id": "first", "second_segment_id": "second"}]}
    path.write_text(json.dumps(value))
    spec, _ = load_feedback_spec(path, {"recordings": [recording]}, "corpus")
    output = probabilities(recording)
    assert feedback_report([(recording, output)], make_decoder(), spec)["passed"] is True
    output[197:204, 0, 1:] = 0
    report = feedback_report([(recording, output)], make_decoder(), spec)
    assert report["passed"] is False
    assert report["distinct_pairs"][0]["bridging_predictions"] == [[1.0, 3.0]]


@pytest.mark.parametrize("change", ["test_record", "unlisted_segment", "wrong_corpus", "empty_acceptance"])
def test_feedback_identity_cannot_use_held_out_or_unreviewed_supervision(tmp_path, change):
    recording, value, path = fixture_feedback(tmp_path)
    expected_hash = "corpus"
    if change == "test_record":
        recording["split"] = "test"
    elif change == "unlisted_segment":
        value["acceptance"]["snap_segments"][0]["segment_id"] = "unlisted"
    elif change == "wrong_corpus":
        expected_hash = "another"
    else:
        value["acceptance"] = {}
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        load_feedback_spec(path, {"recordings": [recording]}, expected_hash)


def test_missing_feedback_outputs_fail_instead_of_silently_passing(tmp_path):
    recording, _, path = fixture_feedback(tmp_path)
    spec, _ = load_feedback_spec(path, {"recordings": [recording]}, "corpus")
    with pytest.raises(ValueError, match="output"):
        feedback_report([], make_decoder(), spec)
    changed = copy.deepcopy(recording)
    changed["split"] = "validation"
    with pytest.raises(ValueError, match="training"):
        feedback_report([(changed, probabilities(recording))], make_decoder(), spec)


def test_separate_snap_output_can_have_no_generation_coverage_and_still_preserve_whole_feedback(tmp_path):
    recording, _, path = fixture_feedback(tmp_path)
    spec, _ = load_feedback_spec(path, {'recordings': [recording]}, 'corpus')
    generation = probabilities(recording)
    snap = generation.copy()
    snap[:, :, 0] = 0
    original = feedback_report([(recording, generation)], make_decoder(), spec)
    report = feedback_report([(recording, generation)], make_decoder(), spec,
                             snap_outputs=[(copy.deepcopy(recording), snap)])
    assert report['passed']
    assert report['whole_sentences'] == original['whole_sentences']
    assert report['distinct_pairs'] == original['distinct_pairs']
    assert report['snaps'] == original['snaps']
    assert feedback_report([(recording, generation)], make_decoder(), spec, snap_outputs=None) == original


def test_true_generation_edges_cannot_hide_false_peaks_in_separate_snap_feedback(tmp_path):
    recording, _, path = fixture_feedback(tmp_path)
    spec, _ = load_feedback_spec(path, {'recordings': [recording]}, 'corpus')
    generation = probabilities(recording)
    snap = generation.copy()
    snap[200, 0, 2] = .9
    report = feedback_report([(recording, generation)], make_decoder(), spec,
                             snap_outputs=[(copy.deepcopy(recording), snap)])
    assert report['whole_sentences'][0]['passed']
    assert report['snaps'][0]['end']['false_internal_candidates'] == [2.0]
    assert not report['passed']


def test_true_snap_edges_cannot_hide_fragmented_generation_feedback(tmp_path):
    recording, _, path = fixture_feedback(tmp_path)
    spec, _ = load_feedback_spec(path, {'recordings': [recording]}, 'corpus')
    snap = probabilities(recording)
    generation = snap.copy()
    generation[200, 0, 1:] = .9
    report = feedback_report([(recording, generation)], make_decoder(), spec,
                             snap_outputs=[(copy.deepcopy(recording), snap)])
    assert report['snaps'][0]['passed']
    assert not report['whole_sentences'][0]['passed'] and not report['passed']


def test_distinct_sentence_feedback_uses_generation_even_if_snap_probabilities_decode_a_bridge(tmp_path):
    recording, value, path = fixture_feedback(tmp_path, [
        {'id': 'first', 'start': 1., 'end': 2., 'slot': 0},
        {'id': 'second', 'start': 2., 'end': 3., 'slot': 0}])
    value['acceptance'] = {'whole_sentence_segments': [], 'snap_segments': [], 'distinct_sentence_pairs': [
        {'recording_id': 'recording', 'first_segment_id': 'first', 'second_segment_id': 'second'}]}
    path.write_text(json.dumps(value))
    spec, _ = load_feedback_spec(path, {'recordings': [recording]}, 'corpus')
    generation = probabilities(recording)
    snap = generation.copy()
    snap[197:204, 0, 1:] = 0
    report = feedback_report([(recording, generation)], make_decoder(), spec,
                             snap_outputs=[(copy.deepcopy(recording), snap)])
    assert report['passed']
    assert report['distinct_pairs'][0]['bridging_predictions'] == []
    assert not feedback_report([(recording, snap)], make_decoder(), spec)['passed']


@pytest.mark.parametrize('fault', ['test', 'validation', 'metadata', 'duplicate', 'shape', 'nan', 'range'])
def test_separate_feedback_outputs_validate_all_records_before_using_required_subset(tmp_path, fault):
    recording, _, path = fixture_feedback(tmp_path)
    spec, _ = load_feedback_spec(path, {'recordings': [recording]}, 'corpus')
    generation = [(recording, probabilities(recording))]
    snap = copy.deepcopy(generation)
    if fault in ('test', 'validation'):
        snap[0][0]['split'] = fault
    elif fault == 'metadata':
        snap[0][0]['segments'][0]['end'] = 2.99
    elif fault == 'duplicate':
        snap += copy.deepcopy(snap)
    elif fault == 'shape':
        snap[0] = snap[0][0], snap[0][1][:-1]
    elif fault == 'nan':
        snap[0][1][0, 0, 0] = np.nan
    else:
        snap[0][1][0, 0, 0] = -1
    with pytest.raises(ValueError):
        feedback_report(generation, make_decoder(), spec, snap_outputs=snap)


def test_an_unused_held_out_feedback_record_cannot_be_smuggled_past_the_required_subset(tmp_path):
    recording, _, path = fixture_feedback(tmp_path)
    spec, _ = load_feedback_spec(path, {'recordings': [recording]}, 'corpus')
    unused = {**recording, 'id': 'unused', 'split': 'test'}
    with pytest.raises(ValueError, match='train'):
        feedback_report([(recording, probabilities(recording)), (unused, probabilities(recording))], make_decoder(), spec)
