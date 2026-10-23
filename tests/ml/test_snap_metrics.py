"""Offline snap metrics use the same bounded nearest-edge rules as the desktop."""

import numpy as np

from koumori.ml.decoder import make_decoder
from koumori.ml.evaluate import snap_metrics


def test_pixel_limit_is_reported_and_offsets_are_not_independent_reference_edges():
    values = np.zeros((300, 1, 3), dtype=np.float32)
    values[100, 0, 1] = values[200, 0, 2] = 1
    gold = [{"start": 1.0, "end": 2.0}]
    fixed = snap_metrics(gold, values, make_decoder())
    zoom = snap_metrics(gold, values, make_decoder(), pixels_per_second=100)
    assert fixed["acceptance"]["end"]["accepted"] == 8
    assert zoom["acceptance"]["end"]["accepted"] == 2
    assert zoom["acceptance"]["end"]["unique_reference_edges"] == 1
    assert zoom["protocol"]["radius_ms"] == 80
    assert zoom["protocol"]["ui_zoom_pixel_limit_applied"] is True


def test_unknown_reference_edges_and_unknown_offset_locations_are_excluded():
    values = np.zeros((300, 1, 3), dtype=np.float32)
    values[100, 0, 1] = values[200, 0, 2] = 1
    result = snap_metrics([{"start": 1.0, "end": 2.0}], values, make_decoder(),
                          known_ranges=[{"start": 1.0, "end": 1.11}])
    assert result["acceptance"]["start"]["eligible"] == 2
    assert result["acceptance"]["end"]["eligible"] == 0
    assert result["acceptance"]["end"]["unique_reference_edges"] == 0
