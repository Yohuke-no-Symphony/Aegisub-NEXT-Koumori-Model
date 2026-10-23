import copy

import numpy as np

from koumori.ml.contextual_snap import calibrate_snap_outputs
from koumori.ml.decoder import make_decoder


def test_joint_snap_grid_includes_inherited_thresholds_and_supports_no_feedback():
    record = {"id": "validation", "split": "validation", "source_group_id": "validation", "duration_seconds": 4,
              "known_ranges": [{"start": 0, "end": 4}],
              "segments": [{"id": "sentence", "start": 1, "end": 3, "slot": 0, "domain": "speech"}]}
    values = np.zeros((400, 1, 3), dtype=np.float32)
    values[100, 0, 1], values[300, 0, 2] = 0.9, 0.9
    values[180, 0, 1:], values[200, 0, 1:] = 0.7, 0.7
    decoder = make_decoder()
    decoder["profiles"]["default"].update(snapStartThreshold=0.8, snapEndThreshold=0.8)
    original = copy.deepcopy(decoder)
    baseline = {edge + "_" + metric: 1.0 for edge in ("start", "end") for metric in ("precision", "recall", "f1")}
    selected, audit = calibrate_snap_outputs([(record, values)], [], decoder, baseline, None)
    assert audit["eligible"]
    assert selected["profiles"]["default"]["snapStartThreshold"] == 0.8
    assert selected["profiles"]["default"]["snapEndThreshold"] == 0.8
    assert decoder == original
