"""Synthetic real-time-grid contracts for terminal-head capacity scoring and sampling."""

from types import SimpleNamespace

import numpy as np
import pytest

from koumori.ml.decoder import make_decoder
from koumori.ml.end_head_probe import measure_end_windows, probe_indices


def decoder():
    value = make_decoder()
    value['profiles']['default'].update(snapEndThreshold=.3, snapRadiusFrames=25)
    return value


def arrays(gold=(64,), candidates=(64,), frames=160, slots=1):
    logits = np.full((1, slots, frames), -20, dtype=np.float32)
    target = np.zeros_like(logits)
    mask = np.ones_like(logits)
    for frame in gold:
        target[0, 0, frame] = 1
    for frame in candidates:
        logits[0, 0, frame] = 4
    return logits, target, mask


@pytest.mark.parametrize('shift,correct,worsened', [(0, 8, 0), (-5, 7, 0), (5, 7, 0),
                                                   (6, 0, 0), (10, 0, 2), (-10, 0, 2)])
def test_true_end_50ms_tolerance_does_not_accept_a_60_to_100ms_shift(shift, correct, worsened):
    values, target, mask = arrays(candidates=(64 + shift,))
    measured = measure_end_windows(values, target, mask, decoder())
    assert measured['reference_count'] == 1
    assert measured['candidate_count'] == 1
    assert measured['eligible'] == 8
    assert measured['accepted'] == (8 if shift == 0 else 7)
    assert measured['correct'] == correct
    assert measured['worsened'] == worsened
    assert measured['matches_50ms'] == int(abs(shift) <= 5)
    assert measured['cases'][0]['hit_gold_frames'] == ([64] if abs(shift) <= 5 else [])
    assert measured['independent_quality_acceptance'] is False


def test_nearest_false_peak_can_steal_capture_even_when_the_true_peak_has_higher_confidence():
    values, target, mask = arrays(candidates=(44, 64))
    values[0, 0, 44], values[0, 0, 64] = 1, 8
    measured = measure_end_windows(values, target, mask, decoder())
    assert measured['matches_50ms'] == 1
    assert measured['accepted'] == 8
    assert measured['correct'] == 5
    assert measured['worsened'] == 2
    changed = values.copy()
    changed[0, 0, 44], changed[0, 0, 64] = 8, 1
    assert measure_end_windows(changed, target, mask, decoder()) == measured


def test_nearest_tie_prefers_the_left_peak_and_has_directional_capture_consequences():
    left, target, mask = arrays(candidates=(44, 64))
    right, _, _ = arrays(candidates=(64, 84))
    left_report = measure_end_windows(left, target, mask, decoder())
    right_report = measure_end_windows(right, target, mask, decoder())
    assert left_report['accepted'] == right_report['accepted'] == 8
    assert left_report['correct'] == 5
    assert right_report['correct'] == 6
    assert left_report['worsened'] == 2
    assert right_report['worsened'] == 1


def test_duplicate_anonymous_slots_do_not_multiply_real_edges_candidates_or_probes():
    values, target, mask = arrays(slots=3)
    values[0, 1:, 64] = 6
    target[0, 1:, 64] = 1
    report = measure_end_windows(values, target, mask, decoder())
    assert report['reference_count'] == report['candidate_count'] == report['matches_50ms'] == 1
    assert report['eligible'] == report['accepted'] == report['correct'] == 8
    assert report['cases'][0]['hit_gold_frames'] == [64]


@pytest.mark.parametrize('probability,published', [(.299, False), (.301, True), (.4, True)])
def test_capture_uses_the_fixed_snap_threshold_rather_than_the_generation_end_threshold(probability, published):
    values, target, mask = arrays()
    values[0, 0, 64] = np.log(probability / (1 - probability))
    measured = measure_end_windows(values, target, mask, decoder())
    assert measured['candidate_count'] == measured['matches_50ms'] == int(published)
    assert measured['eligible'] == 8
    assert measured['accepted'] == measured['correct'] == (8 if published else 0)


def test_capture_respects_the_configured_radius_and_excludes_zero_offset_probes():
    values, target, mask = arrays()
    config = decoder()
    config['profiles']['default']['snapRadiusFrames'] = 10
    measured = measure_end_windows(values, target, mask, config)
    assert measured['eligible'] == 8
    assert measured['accepted'] == measured['correct'] == 4


def test_unique_hit_diagnostics_do_not_replace_one_to_one_matches_for_close_real_ends():
    values, target, mask = arrays(gold=(60, 68), candidates=(64,))
    report = measure_end_windows(values, target, mask, decoder())
    assert report['reference_count'] == 2
    assert report['matches_50ms'] == 1
    assert report['cases'][0]['hit_gold_frames'] == [60, 68]


def test_unknown_cursor_positions_are_skipped_and_fully_unknown_ends_are_not_scored():
    values, target, mask = arrays()
    mask[..., [39, 49, 54]] = 0
    measured = measure_end_windows(values, target, mask, decoder())
    assert measured['eligible'] == measured['accepted'] == measured['correct'] == 5
    mask[..., 64] = 0
    empty = measure_end_windows(values, target, mask, decoder())
    assert empty['reference_count'] == empty['eligible'] == empty['matches_50ms'] == 0
    assert empty['cases'][0]['hit_gold_frames'] == []


def test_actual_media_frame_count_excludes_eof_padding_peaks_that_would_steal_capture():
    values, target, mask = arrays(gold=(69,), candidates=(69, 104), frames=160)
    measured = measure_end_windows(values, target, mask, decoder(), frame_counts=[100])
    assert measured['candidate_count'] == 1
    assert measured['reference_count'] == measured['matches_50ms'] == 1
    assert measured['eligible'] == measured['accepted'] == measured['correct'] == 8
    assert measured['worsened'] == 0
    uncropped = measure_end_windows(values, target, mask, decoder())
    assert uncropped['candidate_count'] == 2
    assert uncropped['correct'] < measured['correct']


@pytest.mark.parametrize('gold,counted', [(0, False), (24, False), (25, False), (26, True),
                                        (134, True), (135, False), (136, False), (159, False)])
def test_capability_requires_more_than_250ms_of_real_media_on_both_sides(gold, counted):
    values, target, mask = arrays(gold=(gold,), candidates=(gold,))
    measured = measure_end_windows(values, target, mask, decoder())
    assert measured['reference_count'] == int(counted)
    assert measured['eligible'] == (8 if counted else 0)


def test_separate_window_counts_and_parent_hit_sets_prevent_a_repaired_edge_hiding_a_lost_edge():
    parent, target, mask = arrays(gold=(60, 100, 140), candidates=(60, 100), frames=200)
    replaced, _, _ = arrays(gold=(60, 100, 140), candidates=(100, 140), frames=200)
    improved, _, _ = arrays(gold=(60, 100, 140), candidates=(60, 100, 140), frames=200)
    before = measure_end_windows(parent, target, mask, decoder())
    after = measure_end_windows(replaced, target, mask, decoder())
    better = measure_end_windows(improved, target, mask, decoder())
    assert before['matches_50ms'] == after['matches_50ms'] == 2
    assert before['cases'][0]['hit_gold_frames'] == [60, 100]
    assert after['cases'][0]['hit_gold_frames'] == [100, 140]
    assert not set(before['cases'][0]['hit_gold_frames']).issubset(after['cases'][0]['hit_gold_frames'])
    assert set(before['cases'][0]['hit_gold_frames']).issubset(better['cases'][0]['hit_gold_frames'])
    combined = measure_end_windows(np.concatenate((parent, replaced)), np.concatenate((target, target)),
                                   np.concatenate((mask, mask)), decoder())
    assert combined['matches_50ms'] == 4
    assert [row['hit_gold_frames'] for row in combined['cases']] == [[60, 100], [100, 140]]


def synthetic_dataset():
    rows = [('speech-a', 'speech-a', 'speech', 40), ('speech-a-copy', 'speech-a', 'speech', 30),
            ('speech-b', 'speech-b', 'speech', 1), ('singing-a', 'singing-a', 'singing', 40),
            ('singing-a-copy', 'singing-a', 'singing', 30), ('singing-b', 'singing-b', 'singing', 1),
            ('review', 'review', 'unknown', 0)]
    recordings = [{'id': name, 'source_group_id': source, 'frame_count': 2048} for name, source, _, _ in rows]
    windows = [(recording, begin) for recording in range(len(rows)) for begin in (0, 1024)]
    target = np.zeros((len(windows), 3, 1024), dtype=np.float32)
    mask = np.ones_like(target)
    capture = np.zeros_like(target)
    parents = {recording: np.full((2, 3, 3, 1024), -2, dtype=np.float32) for recording in range(len(rows))}
    domains = []
    for index, (recording, begin) in enumerate(windows):
        _, _, category, difficulty = rows[recording]
        target[index, 0, 128] = 1
        capture[index, 0, 300:300 + difficulty] = 1
        parents[recording][begin // 1024, 0, 2, 128] = -difficulty - (begin == 1024)
        domains.append(category)
    reviewed = {'selected_windows': [{'recording_id': 'review', 'begin_frame': 1024}]}
    return SimpleNamespace(recordings=recordings, windows=windows, target=target, mask=mask,
                            capture=capture, _parent=parents, domains=domains), reviewed


def test_indices_preserve_two_independent_sources_per_domain_and_review_under_a_valid_tight_budget():
    dataset, reviewed = synthetic_dataset()
    selected = probe_indices(dataset, reviewed, maximum=5)
    assert len(selected) == len(set(selected)) == 5
    for domain in ('speech', 'singing'):
        sources = {dataset.recordings[dataset.windows[index][0]]['source_group_id'] for index in selected
                   if dataset.domains[index] == domain}
        assert len(sources) >= 2
    assert (6, 1024) in [dataset.windows[index] for index in selected]
    assert probe_indices(dataset, reviewed, maximum=5) == selected


def test_default_indices_are_reproducible_unique_and_keep_every_reviewed_window():
    dataset, reviewed = synthetic_dataset()
    reviewed['selected_windows'].append({'recording_id': 'speech-b', 'begin_frame': 0})
    before = dataset.target.copy(), dataset.mask.copy(), dataset.capture.copy()
    first, second = probe_indices(dataset, reviewed), probe_indices(dataset, reviewed)
    assert first == second
    assert len(first) == len(set(first)) <= 12
    selected = {(dataset.recordings[r]['id'], begin) for r, begin in (dataset.windows[i] for i in first)}
    assert {(r['recording_id'], r['begin_frame']) for r in reviewed['selected_windows']} <= selected
    for original, current in zip(before, (dataset.target, dataset.mask, dataset.capture), strict=True):
        np.testing.assert_array_equal(original, current)


def test_indices_do_not_count_endpoints_near_real_eof_as_a_capability_source():
    dataset, reviewed = synthetic_dataset()
    index = len(dataset.windows)
    dataset.recordings.append({'id': 'short-eof', 'source_group_id': 'short-eof', 'frame_count': 1100})
    dataset.windows.append((7, 1024))
    dataset.domains.append('speech')
    target = np.zeros((1, 3, 1024), dtype=np.float32)
    target[0, 0, 60] = 1
    mask = np.zeros_like(target)
    mask[..., :76] = 1
    dataset.target = np.concatenate((dataset.target, target))
    dataset.mask = np.concatenate((dataset.mask, mask))
    dataset.capture = np.concatenate((dataset.capture, np.ones_like(target)))
    dataset._parent[7] = np.full((2, 3, 3, 1024), -100, dtype=np.float32)
    assert index not in probe_indices(dataset, reviewed, maximum=12)


def test_indices_reject_a_budget_that_cannot_keep_domain_sources_and_reviewed_regressions():
    dataset, reviewed = synthetic_dataset()
    with pytest.raises(ValueError):
        probe_indices(dataset, reviewed, maximum=4)
