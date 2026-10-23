import copy
import json

import numpy as np
import pytest

from koumori.ml import candidate_comparison as module
from koumori.ml.decoder import make_decoder


def recording(identity="validation", domain="speech", split="validation"):
    return {"id": identity, "split": split, "source_group_id": "group-" + identity,
            "duration_seconds": 4, "domain": domain, "known_ranges": [{"start": 0, "end": 4}],
            "segments": [{"id": "gold-" + identity, "start": 1, "end": 3, "domain": domain}]}


def probabilities(offset=0):
    values = np.zeros((400, 1, 3), dtype=np.float32)
    values[100 + offset:301 + offset, 0, 0] = 0.9
    values[100 + offset, 0, 1] = 0.9
    values[300 + offset, 0, 2] = 0.9
    return values


def test_real_improvement_passes_all_gates_without_mutating_inputs_or_claiming_independence():
    record, decoder = recording(), make_decoder()
    before = copy.deepcopy((record, decoder))
    baseline, candidate = probabilities(-20), probabilities()
    result = module.compare_candidate_outputs([(record, baseline)], [(copy.deepcopy(record), candidate)], decoder, decoder)
    assert result["eligible"]
    assert all(result["gates"].values())
    assert not result["failures"]
    assert not result["independent_quality_acceptance"]
    assert result["micro"]["all"]["candidate"]["matches_50ms"] == 1
    assert result["actual_snap"]["speech"]["end"]["candidate"]["precision"] == 1
    assert not result["actual_snap"]["singing"]["end"]["available"]
    assert result["actual_snap"]["singing"]["end"]["candidate"]["precision"] is None
    assert result["per_recording"][0]["differences"]["matches_50ms"] == 1
    assert (record, decoder) == before
    np.testing.assert_array_equal(baseline, probabilities(-20))
    np.testing.assert_array_equal(candidate, probabilities())
    json.dumps(result, allow_nan=False)


def test_identical_predictions_cannot_replace_the_current_model():
    outputs, decoder = [(recording(), probabilities())], make_decoder()
    result = module.compare_candidate_outputs(outputs, outputs, decoder, decoder)
    assert not result["eligible"]
    assert result["gates"]["raw_refinement"]
    assert result["failures"][0]["gate"] == "strict_rank"


@pytest.mark.parametrize("split", ["test", "train"])
def test_primary_comparison_rejects_any_nonvalidation_split_before_scoring(monkeypatch, split):
    record, decoder = recording(split=split), make_decoder()
    outputs = [(record, probabilities())]
    monkeypatch.setattr(module, "generation_report", lambda *args: pytest.fail("must validate split before scoring"))
    with pytest.raises(ValueError, match="validation"):
        module.compare_candidate_outputs(outputs, outputs, decoder, decoder)


@pytest.mark.parametrize("change", ["order", "metadata", "duplicate", "missing", "empty"])
def test_identity_order_metadata_uniqueness_and_completeness_are_strict(change):
    baseline = [(recording("a"), probabilities()), (recording("b"), probabilities())]
    candidate = copy.deepcopy(baseline)
    if change == "order":
        candidate.reverse()
    elif change == "metadata":
        candidate[0][0]["segments"][0]["end"] = 3.01
    elif change == "duplicate":
        baseline[1] = baseline[0]
        candidate[1] = candidate[0]
    elif change == "missing":
        candidate.pop()
    else:
        baseline, candidate = [], []
    with pytest.raises(ValueError):
        module.compare_candidate_outputs(baseline, candidate, make_decoder(), make_decoder())


@pytest.mark.parametrize("invalid", ["nan", "range", "channels", "slots"])
def test_invalid_probabilities_and_changed_slot_shape_are_rejected(invalid):
    first, second = probabilities(), probabilities()
    if invalid == "nan":
        second[0, 0, 0] = np.nan
    elif invalid == "range":
        second[0, 0, 0] = 1.1
    elif invalid == "channels":
        second = second[:, :, :2]
    else:
        second = np.repeat(second, 2, axis=1)
    with pytest.raises(ValueError, match="probabilit"):
        module.compare_candidate_outputs([(recording(), first)], [(recording(), second)], make_decoder(), make_decoder())


def reports():
    def report(candidate):
        rows = [{"recording_id": identity, "source_group_id": "group-" + identity,
                 "metrics": {"reference_count": 10, "predicted_count": 12, "matches_50ms": 5,
                             "matched_count": 8, "mean_iou": 0.8},
                 "raw_snap": {edge: {"reference_count": 10, "candidate_count": 10,
                                     "matches_50ms": 8} for edge in ("start", "end")}}
                for identity in ("a", "b")]
        return {"macro_f1_50ms": 0.6 if candidate else 0.5, "recordings": rows,
                "domain_recordings": [{"domain": domain, "metrics": {**rows[index]["metrics"], "f1_50ms": 0.5}}
                                      for index, domain in enumerate(("speech", "singing"))]}
    return report(False), report(True)


def mocked_comparison(monkeypatch, baseline_report, candidate_report, *, snap_change=None,
                      feedback_spec=None, feedback_passed=True):
    first = np.full((400, 1, 3), 0.25, dtype=np.float32)
    second = np.full((400, 1, 3), 0.75, dtype=np.float32)
    baseline = [(recording("a"), first), (recording("b", "singing"), first)]
    candidate = [(copy.deepcopy(record), second) for record, _ in baseline]
    monkeypatch.setattr(module, "generation_report", lambda outputs, decoder:
                        baseline_report if outputs[0][1][0, 0, 0] < 0.5 else candidate_report)

    def snap(references, values, decoder, known, profile):
        counts = {"eligible": 80, "accepted": 60, "correct": 54, "worsened": 3,
                  "unique_reference_edges": 10, "accepted_unique_reference_edges": 9, "candidate_count": 12}
        if snap_change is not None:
            counts.update(snap_change if values[0, 0, 0] > 0.5 else snap_change.get("baseline", {}))
            counts.pop("baseline", None)
        return {"acceptance": {edge: dict(counts) for edge in ("start", "end")}}

    monkeypatch.setattr(module, "snap_metrics", snap)
    options = {}
    if feedback_spec is not None:
        options = {"feedback_spec": feedback_spec,
                   "baseline_feedback_outputs": [(recording("feedback", split="train"), first)],
                   "candidate_feedback_outputs": [(recording("feedback", split="train"), second)]}
        monkeypatch.setattr(module, "feedback_report", lambda outputs, decoder, spec:
                            {"passed": True if outputs[0][1][0, 0, 0] < 0.5 else feedback_passed})
    return module.compare_candidate_outputs(baseline, candidate, make_decoder(), make_decoder(), **options)


def test_raw_edge_regression_is_rejected_even_if_segment_rank_improves(monkeypatch):
    baseline, candidate = reports()
    candidate["recordings"][0]["raw_snap"]["end"]["candidate_count"] = 20
    result = mocked_comparison(monkeypatch, baseline, candidate)
    assert not result["eligible"]
    assert any(row["gate"] == "raw_refinement" and row["metric"] == "end_precision" for row in result["failures"])


@pytest.mark.parametrize("domain", ["all", "speech", "singing"])
@pytest.mark.parametrize("metric", ["matches_50ms", "matched_count"])
def test_micro_counts_cannot_regress_under_improved_macro_metrics(monkeypatch, domain, metric):
    baseline, candidate = reports()
    rows = candidate["recordings"] if domain == "all" else [
        row for row in candidate["domain_recordings"] if row["domain"] == domain]
    rows[0]["metrics"][metric] -= 1
    result = mocked_comparison(monkeypatch, baseline, candidate)
    assert not result["eligible"]
    assert any(row["gate"] == "micro" and row["scope"] == domain and row["metric"] == metric
               for row in result["failures"])
    if metric == "matches_50ms":
        assert any(row["metric"] == "gold_consistent_recall" for row in result["failures"])


@pytest.mark.parametrize("change,metric", [({"correct": 53}, "precision"),
                                           ({"accepted": 59}, "coverage"),
                                           ({"worsened": 4}, "worsened_rate")])
def test_actual_snap_regressions_block_upgrade_globally_and_per_domain(monkeypatch, change, metric):
    baseline, candidate = reports()
    result = mocked_comparison(monkeypatch, baseline, candidate, snap_change=change)
    assert not result["eligible"]
    assert {row["scope"] for row in result["failures"] if row["gate"] == "actual_snap" and row["metric"] == metric} == {
        domain + "." + edge for domain in ("all", "speech", "singing") for edge in ("start", "end")}


@pytest.mark.parametrize("drop,passed", [(0.03, True), (0.031, False)])
def test_per_recording_iou_guard_prevents_large_regressions_hidden_by_other_sources(monkeypatch, drop, passed):
    baseline, candidate = reports()
    candidate["recordings"][0]["metrics"]["mean_iou"] -= drop
    candidate["recordings"][1]["metrics"]["mean_iou"] = 0.9
    result = mocked_comparison(monkeypatch, baseline, candidate)
    assert result["gates"]["raw_refinement"]
    assert result["gates"]["per_recording"] == passed
    assert result["eligible"] == passed
    assert result["per_recording"][0]["differences"]["mean_iou"] == pytest.approx(-drop)


def test_zero_acceptances_report_null_rates_without_nan_or_fake_quality(monkeypatch):
    baseline, candidate = reports()
    counts = {"accepted": 0, "correct": 0, "worsened": 0, "accepted_unique_reference_edges": 0}
    result = mocked_comparison(monkeypatch, baseline, candidate, snap_change={**counts, "baseline": counts})
    observed = result["actual_snap"]["all"]["start"]
    assert observed["available"]
    assert observed["baseline"]["precision"] is None
    assert observed["candidate"]["worsened_rate"] is None
    assert observed["candidate"]["coverage"] == 0
    json.dumps(result, allow_nan=False)


def test_missing_domain_has_no_fabricated_zero_precision_requirement(monkeypatch):
    baseline, candidate = reports()
    baseline["domain_recordings"], candidate["domain_recordings"] = [], []
    result = mocked_comparison(monkeypatch, baseline, candidate)
    assert not result["micro"]["singing"]["available"]
    assert result["micro"]["singing"]["candidate"]["gold_consistent_recall"] is None
    assert result["micro"]["singing"]["passed"]


def test_failed_reviewed_feedback_blocks_an_otherwise_better_candidate(monkeypatch):
    baseline, candidate = reports()
    result = mocked_comparison(monkeypatch, baseline, candidate, feedback_spec={"acceptance": {}}, feedback_passed=False)
    assert not result["eligible"]
    assert result["feedback"]["required"]
    assert result["feedback"]["baseline"]["passed"]
    assert not result["feedback"]["candidate"]["passed"]
    assert any(row["gate"] == "feedback" for row in result["failures"])


def test_feedback_cannot_silently_disappear_or_use_a_test_recording():
    outputs, decoder = [(recording(), probabilities())], make_decoder()
    with pytest.raises(ValueError, match="both"):
        module.compare_candidate_outputs(outputs, outputs, decoder, decoder, feedback_spec={})
    with pytest.raises(ValueError, match="explicit"):
        module.compare_candidate_outputs(outputs, outputs, decoder, decoder, baseline_feedback_outputs=outputs)
    with pytest.raises(ValueError, match="train"):
        module.compare_candidate_outputs(outputs, outputs, decoder, decoder, feedback_spec={},
                                         baseline_feedback_outputs=outputs, candidate_feedback_outputs=outputs)


def dual_outputs(split='validation'):
    record = recording('dual', split=split)
    generation = probabilities()
    old_snap = generation.copy()
    old_snap[:, :, 0] = 0
    old_snap[:, :, 2] = 0
    old_snap[280, 0, 2] = .9
    new_snap = old_snap.copy()
    new_snap[:, :, 2] = 0
    new_snap[300, 0, 2] = .9
    return [(record, generation)], [(copy.deepcopy(record), old_snap)], [(copy.deepcopy(record), new_snap)]


def test_separate_task_outputs_preserve_generation_and_improve_only_snap_without_channel_splicing():
    generation, baseline_snap, candidate_snap = dual_outputs()
    decoder = make_decoder()
    before = copy.deepcopy((generation, baseline_snap, candidate_snap, decoder))
    report = module.compare_candidate_outputs(generation, copy.deepcopy(generation), decoder, decoder,
        baseline_snap_outputs=baseline_snap, candidate_snap_outputs=candidate_snap)
    assert report['eligible'] and all(report['gates'].values())
    assert report['raw']['differences']['end_recall'] == 1
    assert report['raw']['differences']['segment_f1_50ms'] == 0
    assert report['micro']['all']['differences']['matches_50ms'] == 0
    assert report['per_recording'][0]['differences']['mean_iou'] == 0
    assert report['actual_snap']['all']['end']['differences']['precision'] > 0
    assert report['actual_snap']['all']['end']['differences']['coverage'] > 0
    for actual, expected in zip((generation, baseline_snap, candidate_snap), before[:3], strict=True):
        assert actual[0][0] == expected[0][0]
        np.testing.assert_array_equal(actual[0][1], expected[0][1])
    assert decoder == before[3]
    json.dumps(report, allow_nan=False)


def test_generation_snap_report_routes_raw_peaks_independently_and_preserves_original_interval_metrics():
    generation, baseline_snap, candidate_snap = dual_outputs()
    decoder = make_decoder()
    original = module.generation_snap_report(generation, None, decoder)
    old = module.generation_snap_report(generation, baseline_snap, decoder)
    new = module.generation_snap_report(generation, candidate_snap, decoder)
    assert original == module.generation_report(generation, decoder)
    assert old['recordings'][0]['metrics'] == new['recordings'][0]['metrics'] == original['recordings'][0]['metrics']
    assert old['recordings'][0]['raw_snap']['end']['matches_50ms'] == 0
    assert new['recordings'][0]['raw_snap']['end']['matches_50ms'] == 1
    assert old['domain_recordings'] == new['domain_recordings']
    training, _, training_snap = dual_outputs('train')
    assert module.generation_snap_report(training, training_snap, decoder, split='train')['evaluated_split'] == 'train'


def test_explicit_none_snap_arguments_preserve_the_entire_legacy_comparison():
    record, decoder = recording(), make_decoder()
    baseline, candidate = [(record, probabilities(-20))], [(copy.deepcopy(record), probabilities())]
    legacy = module.compare_candidate_outputs(baseline, candidate, decoder, decoder)
    explicit = module.compare_candidate_outputs(baseline, candidate, decoder, decoder,
        baseline_snap_outputs=None, candidate_snap_outputs=None,
        baseline_feedback_snap_outputs=None, candidate_feedback_snap_outputs=None)
    assert explicit == legacy


def test_improved_generation_cannot_hide_regressing_separate_snap_outputs():
    record, decoder = recording(), make_decoder()
    old, new = [(record, probabilities(-20))], [(copy.deepcopy(record), probabilities())]
    report = module.compare_candidate_outputs(old, new, decoder, decoder,
        baseline_snap_outputs=new, candidate_snap_outputs=old)
    assert report['micro']['all']['passed']
    assert not report['eligible'] and not report['gates']['raw_refinement'] and not report['gates']['actual_snap']


def test_improved_separate_snap_cannot_hide_regressing_generation_or_micro_counts():
    generation, old_snap, new_snap = dual_outputs()
    broken = [(copy.deepcopy(generation[0][0]), np.zeros_like(generation[0][1]))]
    report = module.compare_candidate_outputs(generation, broken, make_decoder(), make_decoder(),
        baseline_snap_outputs=old_snap, candidate_snap_outputs=new_snap)
    assert report['actual_snap']['all']['end']['passed']
    assert not report['eligible'] and not report['gates']['micro'] and not report['gates']['per_recording']


@pytest.mark.parametrize('scope', ['baseline_snap_outputs', 'candidate_snap_outputs'])
@pytest.mark.parametrize('fault', ['train', 'test', 'metadata', 'shape', 'nan', 'range', 'missing'])
def test_dual_task_validation_rejects_changed_identity_split_or_probability_before_grading(monkeypatch, scope, fault):
    generation, _, snap = dual_outputs()
    altered = copy.deepcopy(snap)
    if fault in ('train', 'test'):
        altered[0][0]['split'] = fault
    elif fault == 'metadata':
        altered[0][0]['segments'][0]['end'] = 2.9
    elif fault == 'shape':
        altered[0] = altered[0][0], altered[0][1][:, :0]
    elif fault == 'nan':
        altered[0][1][0, 0, 0] = np.nan
    elif fault == 'range':
        altered[0][1][0, 0, 0] = 1.1
    else:
        altered = []
    monkeypatch.setattr(module, 'generation_report', lambda *args, **kwargs: pytest.fail('validate before grading'))
    with pytest.raises(ValueError):
        module.compare_candidate_outputs(generation, generation, make_decoder(), make_decoder(), **{scope: altered})


def test_reviewed_feedback_accepts_generation_and_snap_tasks_from_distinct_strict_training_outputs():
    generation, old_snap, new_snap = dual_outputs()
    feedback, old_feedback_snap, new_feedback_snap = dual_outputs('train')
    spec = {'segments': [{'recording_id': 'dual', 'segment_id': 'gold-dual'}], 'acceptance': {
        'whole_sentence_segments': [{'recording_id': 'dual', 'segment_id': 'gold-dual'}],
        'snap_segments': [{'recording_id': 'dual', 'segment_id': 'gold-dual'}], 'distinct_sentence_pairs': []}}
    report = module.compare_candidate_outputs(generation, generation, make_decoder(), make_decoder(),
        baseline_snap_outputs=old_snap, candidate_snap_outputs=new_snap, feedback_spec=spec,
        baseline_feedback_outputs=feedback, candidate_feedback_outputs=feedback,
        baseline_feedback_snap_outputs=old_feedback_snap, candidate_feedback_snap_outputs=new_feedback_snap)
    assert report['eligible'] and report['feedback']['candidate']['passed']
    assert report['feedback']['candidate']['whole_sentences'][0]['matched'] == [1, 3]
    assert report['feedback']['candidate']['snaps'][0]['end']['true_edge_detected']
    assert not report['feedback']['baseline']['snaps'][0]['end']['true_edge_detected']


@pytest.mark.parametrize('scope', ['baseline_feedback_snap_outputs', 'candidate_feedback_snap_outputs'])
def test_feedback_snap_outputs_require_explicit_reviewed_feedback_and_matching_train_generation(scope):
    generation, _, _ = dual_outputs()
    training, _, snap = dual_outputs('train')
    with pytest.raises(ValueError, match='explicit'):
        module.compare_candidate_outputs(generation, generation, make_decoder(), make_decoder(), **{scope: snap})
    changed = copy.deepcopy(snap)
    changed[0][0]['split'] = 'validation'
    with pytest.raises(ValueError, match='train'):
        module.compare_candidate_outputs(generation, generation, make_decoder(), make_decoder(), feedback_spec={},
            baseline_feedback_outputs=training, candidate_feedback_outputs=training, **{scope: changed})
