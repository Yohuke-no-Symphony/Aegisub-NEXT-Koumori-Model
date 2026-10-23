"""Task-specific probabilities must retain complete recording identity and safe splits."""

import copy

import numpy as np
import pytest

from koumori.ml.prediction_outputs import validate_paired_outputs, validate_prediction_outputs


def outputs(split='validation'):
    return [({'id': identity, 'split': split, 'labels': [{'start': 1, 'end': 2}]},
             np.zeros((100, 2, 3), dtype=np.float32)) for identity in ('first', 'second')]


def test_valid_identity_order_and_readonly_probabilities_are_not_modified():
    first = outputs()
    second = copy.deepcopy(first)
    for _, values in first + second:
        values.flags.writeable = False
    validate_prediction_outputs(first, 'validation')
    validate_paired_outputs(first, second, 'validation')
    assert all(not values.flags.writeable and not np.any(values) for _, values in first + second)


@pytest.mark.parametrize('split', ['train', 'test'])
def test_validation_outputs_reject_other_splits(split):
    with pytest.raises(ValueError, match='validation'):
        validate_prediction_outputs(outputs(split), 'validation')


@pytest.mark.parametrize('split', ['validation', 'test'])
def test_reviewed_training_outputs_reject_other_splits(split):
    with pytest.raises(ValueError, match='train'):
        validate_prediction_outputs(outputs(split), 'train')


def test_frozen_test_is_not_an_allowed_evaluation_scope():
    with pytest.raises(ValueError):
        validate_prediction_outputs(outputs('test'), 'test')


@pytest.mark.parametrize('fault', ['empty', 'entry', 'metadata', 'id', 'duplicate', 'order', 'labels', 'missing', 'shape'])
def test_recording_identity_completeness_and_probability_grid_are_strict(fault):
    first, second = outputs(), outputs()
    if fault == 'empty':
        second = []
    elif fault == 'entry':
        second[0] = (second[0][0],)
    elif fault == 'metadata':
        second[0] = ([], second[0][1])
    elif fault == 'id':
        second[0][0]['id'] = ''
    elif fault == 'duplicate':
        second[1] = second[0]
    elif fault == 'order':
        second.reverse()
    elif fault == 'labels':
        second[0][0]['labels'][0]['end'] = 2.01
    elif fault == 'missing':
        second.pop()
    else:
        second[0] = (second[0][0], np.zeros((101, 2, 3), dtype=np.float32))
    with pytest.raises(TypeError if fault == 'metadata' else ValueError):
        validate_paired_outputs(first, second, 'validation')


@pytest.mark.parametrize('fault', ['nan', 'inf', 'low', 'high', 'complex', 'object', 'bool', 'frames', 'slots', 'heads', 'rank'])
def test_probability_shape_type_finiteness_and_unit_range_are_validated(fault):
    values = outputs()
    probabilities = values[0][1]
    if fault in ('nan', 'inf', 'low', 'high'):
        probabilities[0, 0, 0] = {'nan': np.nan, 'inf': np.inf, 'low': -.001, 'high': 1.001}[fault]
    elif fault == 'complex':
        probabilities = probabilities.astype(np.complex64)
    elif fault == 'object':
        probabilities = probabilities.astype(object)
    elif fault == 'bool':
        probabilities = probabilities.astype(bool)
    elif fault == 'frames':
        probabilities = probabilities[:0]
    elif fault == 'slots':
        probabilities = probabilities[:, :0]
    elif fault == 'heads':
        probabilities = probabilities[:, :, :2]
    else:
        probabilities = probabilities[:, 0]
    values[0] = (values[0][0], probabilities)
    with pytest.raises(ValueError, match='probabilit'):
        validate_prediction_outputs(values, 'validation')
