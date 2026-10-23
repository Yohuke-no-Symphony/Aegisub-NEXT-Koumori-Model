import hashlib

import numpy as np
import pytest

from koumori.ml.contextual_dataset import ContextualTimingDataset
from koumori.ml.frontend import make_frontend


def fixture_recording(tmp_path, split="train"):
    features = tmp_path / (split + "-features.npy")
    np.save(features, np.zeros((1100, 82), dtype=np.float32))
    context = tmp_path / (split + "-context.npy")
    values = np.empty((2, 768, 512), dtype=np.float32)
    values[0] = 1
    values[1] = 2
    np.save(context, values)
    return {"id": split, "split": split, "frame_count": 1100, "features_path": str(features),
            "domain": "speech", "source_group_id": split, "known_ranges": [{"start": 0, "end": 11}],
            "segments": [{"start": 9, "end": 10.9, "slot": 0, "domain": "speech"}],
            "context_features_path": str(context), "context_features_sha256": hashlib.sha256(context.read_bytes()).hexdigest(),
            "context_shape": [2, 768, 512], "context_dtype": "float32", "context_identity": {"test": True}}


def test_context_windows_follow_global_core_grid_and_preserve_original_targets(tmp_path):
    record = fixture_recording(tmp_path)
    dataset = ContextualTimingDataset([record], make_frontend(), 3, "train")
    assert len(dataset) == 2
    first = dataset[0]
    second = dataset[1]
    assert len(first) == 4
    assert first[0].shape == (82, 2048)
    assert first[1].shape == (768, 512)
    assert first[1].dtype == np.float32
    assert np.all(first[1] == 1)
    assert np.all(second[1] == 2)
    assert second[2].shape == (3, 3, 1024)
    assert np.all(second[3][..., 76:] == 0)


def test_context_dataset_never_opens_held_out_test_payload(tmp_path):
    train = fixture_recording(tmp_path)
    test = {**train, "id": "test", "split": "test", "features_path": "/missing/test.npy",
            "context_features_path": "/missing/test-context.npy"}
    dataset = ContextualTimingDataset([train, test], make_frontend(), 3, "train")
    assert len(dataset) == 2
    with pytest.raises(ValueError, match="train or validation"):
        ContextualTimingDataset([train, test], make_frontend(), 3, "test")


@pytest.mark.parametrize("fault", ["missing", "shape", "dtype", "hash", "nonfinite", "metadata"])
def test_corrupt_or_incomplete_context_cache_is_rejected_before_training(tmp_path, fault):
    record = fixture_recording(tmp_path)
    path = tmp_path / "train-context.npy"
    if fault == "missing":
        path.unlink()
    elif fault == "shape":
        np.save(path, np.ones((1, 768, 512), dtype=np.float32))
    elif fault == "dtype":
        np.save(path, np.ones((2, 768, 512), dtype=np.float16))
    elif fault == "hash":
        record["context_features_sha256"] = "0" * 64
    elif fault == "nonfinite":
        values = np.ones((2, 768, 512), dtype=np.float32)
        values[0, 2, 7] = np.nan
        np.save(path, values)
    else:
        record["context_shape"] = [3, 768, 512]
    if path.exists() and fault != "hash":
        record["context_features_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="context|Context"):
        ContextualTimingDataset([record], make_frontend(), 3, "train")
