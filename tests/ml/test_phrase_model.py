"""A frozen prediction stream must stay independent of all review labels during inference."""

from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort
import pytest
import torch

from koumori.ml.decoder import decode, make_decoder
from koumori.ml.phrase_model import (
    export_phrase_model,
    predict_phrases,
    prepare_phrase_training,
    train_phrase_model,
)


class FixedDecision(torch.nn.Module):
    def __init__(self, split, left=0., right=0.):
        super().__init__()
        self.values = torch.tensor([split, left, right], dtype=torch.float32)

    def forward(self, features):
        return self.values.expand(len(features), -1)


def _values(split=True):
    values = np.zeros((400, 2, 3), dtype=np.float32)
    values[20:310, 1, 0] = .94
    values[20, 1, 1] = values[310, 1, 2] = .9
    if split:
        values[120:154, 1, 0] = .36
    else:
        values[120, 1, 2] = values[154, 1, 1] = .82
    return values


def _record(key, split=True):
    segments = [(.2, 1.2), (1.54, 3.1)] if split else [(.2, 3.1)]
    return {"id": key, "split": "train", "duration_seconds": 4, "source_group_id": key,
            "known_ranges": [{"start": 0., "end": 4.}],
            "segments": [{"start": s, "end": e, "slot": 0, "label_quality": "checked_gold", "domain": "speech"}
                          for s, e in segments]}


@pytest.mark.parametrize("split", [True, False])
def test_local_edit_is_conservative_and_does_not_change_frozen_inputs(split):
    d = make_decoder()
    values = _values(split)
    values.flags.writeable = False
    baseline = decode(values, d, 4)
    assert len(baseline) == (2 if split else 1)
    assert predict_phrases(None, values, d, 4) == (baseline, [])
    assert predict_phrases(FixedDecision(.5), values, d, 4) == (baseline, [])
    assert predict_phrases(FixedDecision(float(split)), values, d, 4) == (baseline, [])
    output, changes = predict_phrases(FixedDecision(float(not split)), values, d, 4)
    assert [(s["start"], s["end"]) for s in output] == ([(.2, 3.1)] if split else [(.2, 1.2), (1.54, 3.1)])
    assert all(s["slot"] == 1 and s["lane"] == 0 for s in output)
    assert [c["decision"] for c in changes] == (["join"] if split else ["split"])
    assert decode(values, d, 4) == baseline


@pytest.mark.parametrize("case", ["short", "silence", "turn", "other_voice", "weak", "strong_pair"])
def test_never_swallow_an_independent_utterance_or_cross_anonymous_slots(case):
    d, values = make_decoder(), _values()
    if case == "short":
        values[20:90, 1] = 0
        values[90, 1, 1] = .99
    if case == "silence":
        values[120:154, 1, 0] = 0
    if case == "turn":
        values[154:, 0] = values[154:, 1]
        values[154:, 1] = 0
    if case == "other_voice":
        values[121:151, 0, 0] = .99
    if case == "weak":
        values[124:126, 0, 0] = .95
    if case == "strong_pair":
        values[120, 1, 2] = values[154, 1, 1] = .91
    assert predict_phrases(FixedDecision(.01), values, d, 4) == (decode(values, d, 4), [])
    assert predict_phrases(FixedDecision(.99, -.6, .4), values, d, 4) == (decode(values, d, 4), [])


@pytest.mark.parametrize(("left", "right", "edges"), [(-.6, 0., [114, 154]), (0., -.4, [120, 150]),
                                                       (.6, -.2, [126, 152])])
def test_existing_split_can_refine_one_or_both_edges_without_moving_other_endpoints(left, right, edges):
    values, d = _values(), make_decoder()
    before = decode(values, d, 4)
    assert predict_phrases(FixedDecision(.79, left, right), values, d, 4) == (before, [])
    result, changes = predict_phrases(FixedDecision(.99, left, right), values, d, 4)
    assert len(changes) == 1 and changes[0]["decision"] == "calibrate"
    assert changes[0]["frames"] == edges
    assert [(item["start"], item["end"]) for item in result] == [(.2, edges[0] / 100), (edges[1] / 100, 3.1)]
    for i, shift in enumerate((left, right)):
        if shift == 0.:
            assert result[i] == before[i]


def test_calibration_rejects_crossing_and_does_not_extend_into_silence():
    d, values = make_decoder(), _values()
    values[120:126, 1, 0] = 0.
    assert predict_phrases(FixedDecision(.99, .5), values, d, 4) == (decode(values, d, 4), [])
    values[120:146, 1, 0] = .94
    assert len(decode(values, d, 4)) == 2
    assert predict_phrases(FixedDecision(.99, 1., -1.), values, d, 4) == (decode(values, d, 4), [])


def test_internal_turn_requires_evidence_on_both_sides_and_preserves_simultaneous_activity():
    d, values = make_decoder(), _values(False)
    values[125:150, 0, 0] = .9
    assert predict_phrases(FixedDecision(.99), values, d, 4) == (decode(values, d, 4), [])
    values[:, 0] = 0
    values[120, 1, 2] = .01
    assert predict_phrases(FixedDecision(.99), values, d, 4) == (decode(values, d, 4), [])


def test_editorial_weak_labels_are_not_acoustic_targets_and_annotated_edges_take_priority():
    d = make_decoder()
    first, second, third = _record("a"), _record("b"), _record("c", False)
    second["annotations"] = {"acoustic": [{"start": .2, "end": 3.1, "slot": 1}]}
    third["annotations"] = {"boundaries": [{"time": 1.39, "decision": "split", "slot": 1}]}
    dataset = prepare_phrase_training([(r, _values()) for r in (first, second, third)], d)
    assert len(dataset) == 3
    assert {k: dataset.summary[k] for k in ("editorial", "acoustic", "manual", "split", "join")} == {
        "editorial": 1, "acoustic": 1, "manual": 1, "split": 2, "join": 1}
    assert not dataset.location_mask.any()


def test_training_only_uses_known_regions_and_observes_manual_veto():
    d = make_decoder()
    a, b, c, e = (_record(key, False) for key in "abce")
    a["known_ranges"] = [{"start": 0., "end": 1.2}, {"start": 1.54, "end": 4.}]
    b["annotations"] = {"boundaries": [{"slot": 1, "time": 1.23, "decision": "overlap"}]}
    c["annotations"] = {"acoustic": [{"start": .2, "end": 1.19, "slot": 1}]}
    dataset = prepare_phrase_training([(r, _values()) for r in (a, b, c, e)], d)
    assert dataset.summary["editorial"] == dataset.summary["overlap_veto"] == dataset.summary["acoustic"] == 1
    assert dataset.summary["recordings"] == len(dataset) == 2
    assert dataset.summary["join"] == 1 and dataset.summary["split"] == 0
    with pytest.raises(ValueError, match="both splits and joins"):
        train_phrase_model(dataset)


@pytest.mark.parametrize(("label", "side", "delta"), [((.2, 1.16), 0, -.4), ((1.59, 3.1), 1, .5)])
def test_single_acoustic_review_has_no_unverified_class_or_opposite_edge_gradient(label, side, delta, tmp_path):
    record = _record("partial", False)
    record["annotations"] = {"acoustic": [{"start": label[0], "end": label[1], "slot": 1}]}
    pairs = [(record, _values()), (_record("split"), _values()), (_record("join", False), _values(False))]
    dataset = prepare_phrase_training(pairs, make_decoder())
    assert dataset.summary["examples"] == 3 and dataset.summary["localized"] == 1
    assert dataset.summary["join"] == dataset.summary["split"] == 1
    assert dataset.side_mask[0].tolist() == [side == 0, side == 1]
    assert dataset.location[0, side] == pytest.approx(delta)
    model, _ = train_phrase_model(dataset, epochs=60)
    assert model(dataset.features[:1])[0, side + 1] * delta > 0
    assert torch.count_nonzero(model(dataset.features)[:, 2 - side]) == 0
    path = tmp_path / "single.onnx"
    export_phrase_model(model, dataset, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    for engine in (model, session):
        segments, changes = predict_phrases(engine, _values(), make_decoder(), 4)
        assert [x["decision"] for x in changes] == ["calibrate"]
        assert segments[1 - side] == decode(_values(), make_decoder(), 4)[1 - side]
        assert segments[side]["end" if side == 0 else "start"] == pytest.approx(label[1 - side], abs=.01)


def test_location_radius_is_independent_for_verified_end_and_start():
    record = _record("partial")
    record["annotations"] = {"acoustic": [{"start": .2, "end": 1.3, "slot": 1},
                                          {"start": 1.65, "end": 3.1, "slot": 1}]}
    data = prepare_phrase_training([(record, _values())], make_decoder())
    assert data.summary["split"] == data.summary["localized"] == 1
    assert data.side_mask.tolist() == [[True, False]]
    assert data.location.tolist() == [[1., 0.]]


def test_other_acoustic_slot_cannot_supply_a_missing_side_or_override_the_current_voice():
    record = _record("different-slot")
    verified = [{"start": .2, "end": 1.18, "slot": 0}]
    record["annotations"] = {"acoustic": verified}
    with pytest.raises(ValueError, match="No reviewed"):
        prepare_phrase_training([(record, _values())], make_decoder())
    verified.append({"start": 1.57, "end": 3.1, "slot": 1})
    data = prepare_phrase_training([(record, _values())], make_decoder())
    assert data.side_mask.tolist() == [[False, True]]
    assert data.summary["split"] == data.summary["join"] == 0
    verified[0]["end"] = 1.6
    with pytest.raises(ValueError, match="No reviewed"):
        prepare_phrase_training([(record, _values())], make_decoder())


@pytest.mark.parametrize("decision", ["split", "join"])
def test_checked_decisions_override_ass_overlap_but_never_confirmed_acoustic_overlap(decision):
    record = _record("review")
    record["segments"][0]["end"] = 1.7
    record["segments"][1]["slot"] = 1
    record["annotations"] = {"boundaries": [{"slot": 1, "time": 1.31, "decision": decision}]}
    data = prepare_phrase_training([(record, _values())], make_decoder())
    assert data.summary["manual"] == data.summary[decision] == 1
    assert not data.location_mask.any()
    record["annotations"]["acoustic"] = record["segments"]
    with pytest.raises(ValueError, match="No reviewed"):
        prepare_phrase_training([(record, _values())], make_decoder())


@pytest.mark.parametrize("reason", ["test", "validation", "unchecked", "duplicate", "nonfinite"])
def test_reject_ineligible_training_data(reason):
    r, v = _record("a"), _values()
    if reason in ("validation", "test"):
        r["split"] = reason
    if reason == "unchecked":
        r["segments"][0]["label_quality"] = "proposal"
    if reason == "nonfinite":
        v[0, 0, 2] = np.nan
    with pytest.raises(ValueError):
        prepare_phrase_training([(r, v)] * (2 if reason == "duplicate" else 1), make_decoder())


def test_fit_and_dynamic_export_share_decisions_on_unseen_batch_sizes(tmp_path):
    d = make_decoder()
    data = []
    for i in range(16):
        r = _record(str(i), bool(i % 2))
        if i % 2:
            r["annotations"] = {"acoustic": [{"start": .2, "end": 1.21, "slot": 1},
                                             {"start": 1.56, "end": 3.1, "slot": 1}],
                                "known_ranges": [{"start": 0., "end": 4.}]}
        data.append((r, _values(not i % 2)))
    dataset = prepare_phrase_training(iter(data), d)
    assert dataset.summary["acoustic"] == 8
    assert int(dataset.location_mask.sum()) == 8
    state = torch.random.get_rng_state()
    model, stats = train_phrase_model(dataset, seed=17, epochs=60)
    assert not model.training and torch.equal(state, torch.random.get_rng_state())
    assert stats["final_loss"] < stats["initial_loss"]
    path = tmp_path / "decisions.onnx"
    exported = export_phrase_model(model, dataset, path)
    assert exported["max_absolute_error"] < 1e-5
    with pytest.raises(FileExistsError):
        export_phrase_model(model, dataset, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    for values, decision in ((_values(), "join"), (_values(False), "split")):
        ref = predict_phrases(model, values, d, 4)
        actual = predict_phrases(session, values, d, 4)
        assert ref[0] == actual[0]
        assert [x["decision"] for x in ref[1]] == [x["decision"] for x in actual[1]] == [decision]
        if decision == "split":
            assert actual[1][0]["frames"] == pytest.approx([121, 156], abs=1)
    json.dumps([stats, exported, dataset.summary], allow_nan=False)


def test_one_base_phrase_cannot_be_consumed_by_two_adjacent_edits():
    values, d = _values(), make_decoder()
    values[215:237, 1, 0] = .34
    assert len(decode(values, d, 4)) == 3
    corrected, changes = predict_phrases(FixedDecision(.01), values, d, 4)
    assert len(changes) == 1
    assert [(s["start"], s["end"]) for s in corrected] == [(.2, 2.15), (2.37, 3.1)]


def test_predicted_offsets_never_produce_a_negative_gap_or_fragments():
    values, d = _values(False), make_decoder()
    moved, _ = predict_phrases(FixedDecision(.99, -.7, .5), values, d, 4)
    assert [moved[0]["end"], moved[1]["start"]] == [1.13, 1.59]
    values[154, 1, 1] = 0
    values[130, 1, 1] = .4
    assert predict_phrases(FixedDecision(.99, 1., -1.), values, d, 4) == (decode(values, d, 4), [])
    values[120, 1, 2] = values[130, 1, 1] = 0
    values[40, 1, 2] = values[90, 1, 1] = .95
    assert predict_phrases(FixedDecision(.99, -1., 1.), values, d, 4) == (decode(values, d, 4), [])


def test_anonymous_slot_permutation_does_not_change_learned_features_or_targets():
    inputs = [(_record("x", True), _values(True)), (_record("y", False), _values(False))]
    before = prepare_phrase_training(inputs, make_decoder())
    after = prepare_phrase_training([(r, p[:, ::-1]) for r, p in inputs], make_decoder())
    assert torch.equal(before.split, after.split)
    assert torch.equal(before.features, after.features)
    model, _ = train_phrase_model(before, epochs=3)
    assert torch.count_nonzero(model(before.features)[:, 1:]) == 0


def test_annotated_silence_cannot_fall_back_to_editorial_and_partial_labels_do_not_cross_unknown_audio():
    a, b = _record("silent"), _record("crossing")
    a["annotations"] = {"known_ranges": [{"start": .0, "end": 4.}]}
    b["known_ranges"] = [{"start": .2, "end": 3.1}]
    b["segments"][1]["end"] = 4.
    with pytest.raises(ValueError, match="No reviewed"):
        prepare_phrase_training([(a, _values()), (b, _values())], make_decoder())


def test_conflicting_manual_decisions_are_not_counted_as_supervision():
    record = _record("test_conflict")
    record["annotations"] = {"boundaries": [{"slot": 1, "time": 1.21, "decision": "join"},
                                             {"slot": 1, "time": 1.22, "decision": "split"}]}
    with pytest.raises(ValueError, match="No reviewed"):
        prepare_phrase_training([(record, _values())], make_decoder())


def test_no_partial_edits_on_invalid_prediction():
    with pytest.raises(ValueError, match="Expected finite"):
        predict_phrases(FixedDecision(float("nan")), _values(), make_decoder(), 4)
