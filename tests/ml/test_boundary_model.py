"""Supervision contracts for the experimental acoustic endpoint network."""

import numpy as np
import onnxruntime as ort
import pytest
import torch

from koumori.ml.boundary_model import (
    BoundaryModel,
    export_boundary_model,
    predict_boundaries,
    prepare_boundary_training,
    train_boundary_model,
)
from koumori.ml.decoder import decode, make_decoder


@pytest.fixture
def frontend():
    return {"featureCount": 82, "sampleRate": 16000, "hopSamples": 160,
            "normalizationMean": [0.] * 82, "normalizationStd": [1.] * 82}


def _row(tmp_path, *, split="train", annotations=None, key="a"):
    path = tmp_path / f"{key}.npy"
    values = np.random.default_rng(42).standard_normal((547, 82), dtype=np.float32)
    values[196, 81] = 15.
    np.save(path, values, allow_pickle=False)
    segments = [{"start": a, "end": b, "slot": 0, "domain": "singing", "label_quality": "checked_gold"}
                for a, b in ((.1, 2.), (2.4, 5.3))]
    record = {"split": split, "id": key, "duration_seconds": 5.47, "frame_count": len(values),
              "features_path": str(path), "source_group_id": f"group-{key}",
              "segments": segments, "known_ranges": [{"start": 0., "end": 5.47}],
              "annotations": {"edges": [], "acoustic": [], "known_ranges": [], "boundaries": [],
                              **(annotations or {})}}
    frozen = np.zeros((547, 3, 3), np.float32)
    frozen[10:530, 2, 0] = .94
    frozen[10, 2, 1] = frozen[530, 2, 2] = .95
    return record, frozen


@pytest.mark.parametrize("split", ["train", "validation"])
def test_editorial_only_uses_coarse_presence_and_is_independent_of_ass_slot(tmp_path, frontend, split):
    record, values = _row(tmp_path, split=split)
    before = values.copy()
    ds = prepare_boundary_training([(record, values)], frontend, split=split)
    assert ds.summary["weak_only"] and not ds.summary["manual_edges"]
    assert ds.summary["weak_split"] > 0 and ds.summary["weak_join"] > 0
    assert ds.masks.count_nonzero() == ds.targets.count_nonzero() == 0
    changed = prepare_boundary_training([(record, values[:, [0, 2, 1]])], frontend, split=split)
    assert torch.equal(ds.features, changed.features)
    assert torch.equal(ds.bags, changed.bags)
    assert np.array_equal(before, values)


@pytest.mark.parametrize("edge,channel", [("end", 2), ("start", 1)])
def test_one_checked_side_cannot_label_unknown_slots_or_the_adjacent_edge(tmp_path, frontend, edge, channel):
    labels = {"edges": [{"time": 1.96, "slot": 2, "edge": edge}]}
    row, values = _row(tmp_path, annotations=labels)
    row["known_ranges"] = []
    data = prepare_boundary_training([(row, values)], frontend)
    assert not data.summary["weak_only"] and data.summary["manual_edges"] == 1
    assert data.masks[:, [0, 3 - channel]].count_nonzero() == 0
    assert data.masks[:, channel].count_nonzero() == 1
    assert data.targets[:, channel].max() == 1
    assert data.bags.count_nonzero() == 0


def test_unresolved_blind_review_cannot_fall_back_to_an_editorial_target(tmp_path, frontend):
    row, values = _row(tmp_path, annotations={"unresolved_blind_ranges": [{"start": 0., "end": 5.47}]})
    with pytest.raises(ValueError, match="No usable"):
        prepare_boundary_training([(row, values)], frontend)


def test_ai_localization_is_an_independent_weak_bag_and_not_a_checked_frame(tmp_path, frontend):
    row, values = _row(tmp_path)
    row["known_ranges"] = []
    weak = {"a": {"start": [.18], "end": [5.1]}}
    data = prepare_boundary_training([(row, values)], frontend, listening=weak)
    assert data.summary["weak_only"] and not data.summary["has_masks"]
    assert data.summary["listening_start"] == data.summary["listening_end"] == 1
    assert data.summary["manual_edges"] == data.summary["usable_end"] == 0
    assert data.bags.count_nonzero() == data.masks.count_nonzero() == data.targets.count_nonzero() == 0
    assert data.peaks[0, 0].count_nonzero() == data.peaks[1, 1].count_nonzero() == 11
    assert data.peaks[0, 1].count_nonzero() == data.peaks[1, 0].count_nonzero() == 0
    _, summary = train_boundary_model(data, mode="end", seed=17, epochs=3)
    assert summary["weak_only"] and summary["final_loss"] < summary["initial_loss"]


def test_ai_cannot_override_manual_labels_or_train_on_validation_or_competing_slots(tmp_path, frontend):
    row, values = _row(tmp_path, annotations={"edges": [{"time": 1.99, "slot": 2, "edge": "end"}]})
    values[365:410, 0, 0] = .95
    weak = {"a": {"start": [3.7], "end": [2.05]}}
    data = prepare_boundary_training([(row, values)], frontend, listening=weak)
    assert data.summary["manual_edges"] == 1
    assert data.summary["listening_skipped"] == 2 and not data.peaks.count_nonzero()
    with pytest.raises(ValueError, match="training"):
        prepare_boundary_training([_row(tmp_path, split="validation")], frontend,
                                  split="validation", listening=weak)


def test_verified_ranges_distinguish_silence_from_unknown_and_preserve_manual_priority(tmp_path, frontend):
    labels = {"acoustic": [{"start": 1.1, "end": 1.96, "slot": 2}],
              "known_ranges": [{"start": .9, "end": 2.6}],
              "boundaries": [{"time": 2.2, "slot": 2, "decision": "join"}]}
    row, values = _row(tmp_path, annotations=labels)
    ds = prepare_boundary_training([(row, values)], frontend)
    assert not ds.summary["weak_only"] and ds.summary["manual_edges"] == 2
    assert ds.summary["manual_join"] == 1 and not ds.summary["weak_split"]
    assert (ds.targets[:, 0] > 0).any()
    assert ((ds.masks[:, 0] > 0) & (ds.targets[:, 0] == 0)).any()
    assert not (ds.targets[ds.masks == 0] != 0).any()


def test_veto_and_partial_ranges_do_not_fabricate_weak_split_evidence(tmp_path, frontend):
    row, values = _row(tmp_path, annotations={"boundaries": [{"time": 2.1, "slot": 2, "decision": "overlap"}]})
    assert not prepare_boundary_training([(row, values)], frontend).summary["weak_split"]
    row["annotations"]["boundaries"] = []
    row["known_ranges"] = [{"start": .1, "end": 2.}, {"start": 2.4, "end": 5.3}]
    ds = prepare_boundary_training([(row, values)], frontend)
    assert ds.summary["weak_join"] > 0 and not ds.summary["weak_split"]


def test_split_verification_precedes_opening_a_cache(tmp_path, frontend):
    row, values = _row(tmp_path, split="test")
    row["features_path"] = "/missing"
    for split in ("train", "test", "validation"):
        with pytest.raises(ValueError):
            prepare_boundary_training([(row, values)], frontend, split=split)


def test_refuse_duplicate_recordings_unknown_quality_and_overlapping_validation(tmp_path, frontend):
    row = _row(tmp_path)
    with pytest.raises(ValueError):
        prepare_boundary_training([row, row], frontend)
    data = prepare_boundary_training([row], frontend)
    dev = prepare_boundary_training([_row(tmp_path, split="validation")], frontend, split="validation")
    with pytest.raises(ValueError, match="source|overlap"):
        train_boundary_model(data, validation=dev)
    with pytest.raises(ValueError):
        train_boundary_model(dev)
    row[0]["segments"][0]["label_quality"] = "suggested"
    with pytest.raises(ValueError):
        prepare_boundary_training([row], frontend)


@pytest.mark.parametrize("mode", ["end", "both"])
def test_sidecar_has_no_effect_until_fit_and_never_mutates_parent_or_other_voices(tmp_path, frontend, mode):
    row, values = _row(tmp_path)
    raw = np.load(row["features_path"])
    values[130:230, 0, 0] = .87
    model = BoundaryModel(mode).eval()
    before = values.copy()
    assert np.array_equal(values, predict_boundaries(model, raw, values, frontend))
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(.02)
    result = predict_boundaries(model, raw, values, frontend)
    assert np.array_equal(result[:, :2], values[:, :2])
    assert np.array_equal(result[130:230], values[130:230])
    if mode == "end":
        assert np.array_equal(result[:, :, :2], values[:, :, :2])
    assert np.any(result[:, 2, 2] != values[:, 2, 2])
    assert np.array_equal(result, predict_boundaries(model, raw, values[:, [2, 0, 1]], frontend)[:, [1, 2, 0]])
    assert np.array_equal(before, values)


@pytest.mark.parametrize("mode", ["end", "both"])
def test_training_reproducibility_and_cpu_onnx_for_dynamic_batches(tmp_path, frontend, mode):
    row, values = _row(tmp_path)
    data = prepare_boundary_training([(row, values)], frontend)
    dev = prepare_boundary_training([_row(tmp_path, split="validation", key="b")], frontend, split="validation")
    first, summary = train_boundary_model(data, mode=mode, seed=29, epochs=5, validation=dev)
    second, replica = train_boundary_model(data, mode=mode, seed=29, epochs=5, validation=dev)
    assert summary == replica and summary["weak_only"]
    assert summary["epochs"] <= 5 and summary["seed"] == 29 and summary["mode"] == mode
    raw = np.load(row["features_path"])
    expected = predict_boundaries(first, raw, values, frontend)
    assert np.array_equal(expected, predict_boundaries(second, raw, values, frontend))
    path = tmp_path / "branch.onnx"
    meta = export_boundary_model(first, data, path)
    assert meta["max_absolute_error"] < 1e-5 and len(meta["sha256"]) == 64
    with pytest.raises(FileExistsError):
        export_boundary_model(first, data, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    result = predict_boundaries(session, raw, values, frontend)
    np.testing.assert_allclose(result, expected, atol=1e-5, rtol=1e-5)
    def bounds(spans):
        return [(r["start"], r["end"], r["slot"]) for r in spans]

    assert bounds(decode(result, make_decoder(), 5.47)) == bounds(decode(expected, make_decoder(), 5.47))


def test_endpoint_supervision_reduces_loss_without_shifting_other_heads(tmp_path, frontend):
    row, values = _row(tmp_path, annotations={"edges": [{"time": 1.96, "slot": 2, "edge": "end"}]})
    row["known_ranges"] = []
    train = prepare_boundary_training([(row, values)], frontend)
    model, summary = train_boundary_model(train, mode="end", epochs=12)
    assert not summary["weak_only"] and summary["final_loss"] < summary["initial_loss"]
    raw = np.load(row["features_path"])
    result = predict_boundaries(model, raw, values, frontend)
    assert result[196, 2, 2] > values[196, 2, 2] + .1
    assert np.array_equal(result[:, :, :2], values[:, :, :2])


def test_bad_shapes_and_nonfinite_data_fail_closed(tmp_path, frontend):
    row, values = _row(tmp_path)
    raw = np.load(row["features_path"])
    model = BoundaryModel("both")
    with pytest.raises(ValueError):
        predict_boundaries(model, raw[:-1], values, frontend)
    values[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        predict_boundaries(model, raw, values, frontend)


def test_end_only_must_report_weak_status_when_only_start_is_supervised(tmp_path, frontend):
    row, values = _row(tmp_path, annotations={"edges": [{"time": 1.96, "slot": 2, "edge": "start"}]})
    data = prepare_boundary_training([(row, values)], frontend)
    _, stats = train_boundary_model(data, mode="end", epochs=1)
    assert not data.summary["weak_only"] and stats["weak_only"]
    assert data.summary["usable_start"] == 1 and data.summary["usable_end"] == 0


def test_reviewed_competitor_vetoes_even_when_teacher_failed_to_detect_overlap(tmp_path, frontend):
    row, values = _row(tmp_path, annotations={"acoustic": [{"start": .1, "end": 2., "slot": 2},
                                                          {"start": 1., "end": 2.4, "slot": 0}]})
    data = prepare_boundary_training([(row, values)], frontend)
    assert data.summary["usable_end"] == 0
    assert data.summary["usable_start"] == 1
    assert not data.targets[:, 2].any()


def test_scene_sampling_is_source_aware_and_domain_balanced(tmp_path, frontend):
    small = _row(tmp_path)
    others = [_row(tmp_path, key=f"utt{i}") for i in range(3)]
    for row, _ in others:
        for segment in row["segments"]:
            segment["domain"] = "speech"
    data = prepare_boundary_training([small, *others], frontend)
    n = data.summary["domains"]["singing"]
    assert data.weights[:n].sum().item() == pytest.approx(data.weights[n:].sum().item())


def test_uniform_validation_plateau_stops_after_three_rounds(tmp_path, frontend):
    row, values = _row(tmp_path)
    row["segments"] = row["segments"][:1]
    data = prepare_boundary_training([(row, values)], frontend)
    _, stats = train_boundary_model(data, mode="both", seed=17, epochs=12)
    assert stats["best_epoch"] == 1 and stats["epochs"] == 4
