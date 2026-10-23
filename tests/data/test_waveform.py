import struct

import numpy as np

from koumori.data.waveform import align_float_wave, inspect_wave


def write_float_wave(path, values):
    data = np.asarray(values, dtype="<f4").tobytes()
    path.write_bytes(struct.pack("<4sI4s", b"RIFF", len(data) + 36, b"WAVE")
                     + struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 1, 16000, 64000, 4, 32)
                     + struct.pack("<4sI", b"data", len(data)) + data)


def test_float_alignment_preserves_samples_and_only_changes_tail(tmp_path):
    path = tmp_path / "float.wav"
    write_float_wave(path, [0, .25, -.5])
    align_float_wave(path, 5, 16000)
    info = inspect_wave(path)
    assert info["frames"] == 5
    assert info["encoding"] == 3
    data = np.frombuffer(path.read_bytes()[info["data_offset"]:], dtype="<f4")
    np.testing.assert_array_equal(data, [0, .25, -.5, 0, 0])
    align_float_wave(path, 2, 16000)
    info = inspect_wave(path)
    data = np.frombuffer(path.read_bytes()[info["data_offset"]:], dtype="<f4")
    np.testing.assert_array_equal(data, [0, .25])
