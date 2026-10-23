import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from koumori.ml import end_head_dataset as module
from koumori.ml.data import make_targets
from koumori.ml.decoder import make_decoder
from koumori.ml.end_head_loss import align_end_targets
from koumori.ml.export import file_hash
from koumori.ml.frontend import save_json


def cache_fixture(tmp_path):
    records = []
    order = [2, 0, 1]
    for split in ("train", "validation"):
        root = tmp_path / split
        root.mkdir()
        record = {"id": split, "split": split, "source_group_id": split, "frame_count": 1080,
                  "duration_seconds": 10.8, "domain": "speech", "capacity": 3,
                  "known_ranges": [{"start": 0.2, "end": 10.7}],
                  "segments": [{"id": f"{split}-{slot}", "start": start, "end": end, "slot": slot,
                                "domain": "speech", "label_quality": "checked_gold"}
                               for slot, (start, end) in enumerate(((0.3, 10.22), (0.4, 10.26), (0.45, 10.6)))]}
        parents = []
        for begin in (0, 1024):
            targets, _ = make_targets(record["segments"], record["known_ranges"], begin, 1080, 3)
            parents.append(targets[order] * 12 - 6)
        parents = np.stack(parents).astype(np.float32)
        parents[0, :, 2, 1000] = 6
        arrays = {"fused": np.arange(2 * 4 * 1024, dtype=np.float32).reshape(2, 4, 1024) / 1000,
                  "acoustic": np.zeros((2, 3, 3, 1024), dtype=np.float32), "parent": parents}
        for name, values in arrays.items():
            path = root / (name + ".npy")
            np.save(path, values, allow_pickle=False)
            record.update({f"end_cache_{name}_path": str(path), f"end_cache_{name}_sha256": file_hash(path),
                           f"end_cache_{name}_shape": list(values.shape)})
        records.append(record)
    records.append({"id": "test-never-read", "split": "test"})
    return {"complete": True, "slots": 3, "recordings": records,
            "prepared_corpus_sha256": "a" * 64, "parent_initialization": {"manifestSha256": "b" * 64}}


def dataset(cache, output, split="train"):
    return module.FrozenEndDataset(cache, {}, split, make_decoder(), output)


def test_full_record_end_protection_crosses_both_1024_core_boundaries_and_keeps_unknown_padding(tmp_path):
    cache = cache_fixture(tmp_path)
    result = dataset(cache, tmp_path / "supervision")
    assert result.windows == [(0, 0), (0, 1024)]
    assert result.protection[0, :, 1017:1024].all()
    assert result.protection[1, :, :8].all()
    assert result.protection[1, :, 31:42].all()
    assert not result.mask[0, :, :20].any()
    assert not result.mask[1, :, 46:].any()
    assert not result.capture[1, :, 46:].any()
    assert not result.protection[1, :, 56:].any()
    assert result.capture[0, :, 997:1004].all()
    assert not np.any((result.capture > 0) & (result.protection > 0))
    assert not np.any((result.capture > 0) & (result.mask == 0))
    assert not np.any((result.capture > 0) & (result.target > 0))
    metadata = json.loads((tmp_path / "supervision/supervision.json").read_text())
    assert metadata["capture_reports"][0]["split"] == "train"
    assert metadata["capture_negative_frame_slots"] > 0
    assert set(metadata["payloads"]) == {"target.npy", "mask.npy", "capture.npy", "protection.npy", "assignment.npy"}


def test_pit_alignment_is_frozen_in_physical_parent_slot_order_with_masks(tmp_path):
    cache = cache_fixture(tmp_path)
    result = dataset(cache, tmp_path / "supervision")
    record = cache["recordings"][0]
    parent = np.load(record["end_cache_parent_path"], allow_pickle=False)
    for index, begin in enumerate((0, 1024)):
        targets, masks = make_targets(record["segments"], record["known_ranges"], begin, 1080, 3)
        expected_target, expected_mask, assignment = align_end_targets(
            torch.from_numpy(parent[index:index + 1]), torch.from_numpy(targets[None]), torch.from_numpy(masks[None]))
        np.testing.assert_array_equal(result.target[index], expected_target[0, :, 2].numpy())
        np.testing.assert_array_equal(result.mask[index], expected_mask[0, :, 2].numpy())
        np.testing.assert_array_equal(result.assignment[index], assignment[0].numpy())
        assert result.assignment[index].tolist() == [2, 0, 1]


def test_validation_never_mines_capture_negatives_and_never_reads_test_payloads(tmp_path, monkeypatch):
    cache = cache_fixture(tmp_path)
    monkeypatch.setattr(module, "make_capture_negative_mask", lambda *args: pytest.fail("validation must not mine negatives"))
    result = dataset(cache, tmp_path / "validation-supervision", "validation")
    assert len(result) == 2
    assert not result.capture.any()
    metadata = json.loads((tmp_path / "validation-supervision/supervision.json").read_text())
    assert metadata["capture_reports"] == []
    assert metadata["identity"]["records"][0]["id"] == "validation"


def test_samples_are_independent_copies_and_canonical_parent_logits_discard_padding(tmp_path):
    cache = cache_fixture(tmp_path)
    result = dataset(cache, tmp_path / "supervision")
    sample = result[1]
    assert [array.shape for array in sample] == [(4, 1024), *((3, 1024),) * 6]
    original = [value.copy() for value in sample]
    for value in sample:
        value[:] = 123
    for expected, actual in zip(original, result[1], strict=True):
        np.testing.assert_array_equal(expected, actual)
    record = cache["recordings"][0]
    parent = np.load(record["end_cache_parent_path"], allow_pickle=False)
    actual = module.cached_logits(record)
    assert actual.shape == (1080, 3, 3)
    np.testing.assert_array_equal(actual[1024:1080], parent[1, :, :, :56].transpose(2, 0, 1))


def test_verified_supervision_reuse_does_not_realign_remine_or_rewrite(tmp_path, monkeypatch):
    cache = cache_fixture(tmp_path)
    output = tmp_path / "supervision"
    first = dataset(cache, output)
    before = {path.name: (file_hash(path), path.stat().st_mtime_ns, path.stat().st_ino) for path in output.iterdir()}
    monkeypatch.setattr(module, "align_end_targets", lambda *args: pytest.fail("assignments must remain fixed"))
    monkeypatch.setattr(module, "make_capture_negative_mask", lambda *args: pytest.fail("capture masks must remain fixed"))
    second = dataset(cache, output)
    np.testing.assert_array_equal(second.assignment, first.assignment)
    assert {path.name: (file_hash(path), path.stat().st_mtime_ns, path.stat().st_ino) for path in output.iterdir()} == before


def test_unknown_and_media_padding_parent_logits_cannot_change_fixed_known_pit_supervision(tmp_path):
    cache = cache_fixture(tmp_path)
    first = dataset(cache, tmp_path / "first-supervision")
    record = cache["recordings"][0]
    path = Path(record["end_cache_parent_path"])
    values = np.load(path, allow_pickle=False).copy()
    values[0, :, :, :20] = 1000
    values[1, :, :, 47:] = 1000
    np.save(path, values, allow_pickle=False)
    record["end_cache_parent_sha256"] = file_hash(path)
    changed = dataset(cache, tmp_path / "changed-supervision")
    np.testing.assert_array_equal(changed.assignment, first.assignment)
    np.testing.assert_array_equal(changed.target, first.target)
    np.testing.assert_array_equal(changed.mask, first.mask)
    assert not changed.capture[1, :, 46:].any()


def test_non_fp32_frozen_feature_cache_is_rejected_even_when_its_metadata_hash_matches(tmp_path):
    cache = cache_fixture(tmp_path)
    record = cache["recordings"][0]
    path = Path(record["end_cache_fused_path"])
    np.save(path, np.load(path, allow_pickle=False).astype(np.float64), allow_pickle=False)
    record["end_cache_fused_sha256"] = file_hash(path)
    with pytest.raises(ValueError, match="shape or dtype"):
        dataset(cache, tmp_path / "supervision")


@pytest.mark.parametrize("change", ["missing_payload", "metadata_identity", "metadata_signature", "labels", "parent_payload"])
def test_supervision_and_parent_identity_changes_are_rejected(tmp_path, change):
    cache = cache_fixture(tmp_path)
    output = tmp_path / "supervision"
    dataset(cache, output)
    path = output / "supervision.json"
    metadata = json.loads(path.read_text())
    if change == "missing_payload":
        metadata["payloads"].pop("target.npy")
    elif change == "metadata_identity":
        metadata["identity"]["decoder"]["profiles"]["default"]["snapEndThreshold"] = 0.7
    elif change == "metadata_signature":
        metadata["identity_sha256"] = "0" * 64
    elif change == "labels":
        cache["recordings"][0]["segments"][0]["end"] = 10.21
    else:
        parent_path = Path(cache["recordings"][0]["end_cache_parent_path"])
        parent_path.write_bytes(parent_path.read_bytes() + b"changed")
    save_json(path, metadata)
    with pytest.raises(ValueError):
        dataset(cache, output)


@pytest.mark.parametrize("change", ["assignment", "nan_target", "range_mask", "target_dtype", "target_shape"])
def test_rehashed_but_semantically_invalid_supervision_is_rejected(tmp_path, change):
    cache = cache_fixture(tmp_path)
    output = tmp_path / "supervision"
    dataset(cache, output)
    name = "assignment.npy" if change == "assignment" else "mask.npy" if change == "range_mask" else "target.npy"
    values = np.load(output / name, allow_pickle=False).copy()
    if change == "assignment":
        values[0] = [0, 0, 2]
    elif change == "nan_target":
        values[0, 0, 0] = np.nan
    elif change == "range_mask":
        values[0, 0, 0] = 2
    elif change == "target_dtype":
        values = values.astype(np.float64)
    else:
        values = values[:, :, :-1]
    np.save(output / name, values, allow_pickle=False)
    metadata_path = output / "supervision.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["payloads"][name] = file_hash(output / name)
    save_json(metadata_path, metadata)
    with pytest.raises(ValueError):
        dataset(cache, output)


@pytest.mark.parametrize("change", ["split", "incomplete", "foreign_output"])
def test_heldout_incomplete_or_unrelated_outputs_cannot_create_training_supervision(tmp_path, change):
    cache = cache_fixture(tmp_path)
    output, split = tmp_path / "supervision", "train"
    if change == "split":
        split = "test"
    elif change == "incomplete":
        cache["complete"] = False
    else:
        output.mkdir()
        (output / "keep.txt").write_text("preserve")
    before = copy.deepcopy(cache)
    with pytest.raises(ValueError):
        dataset(cache, output, split)
    assert cache == before
    if change == "foreign_output":
        assert (output / "keep.txt").read_text() == "preserve"
