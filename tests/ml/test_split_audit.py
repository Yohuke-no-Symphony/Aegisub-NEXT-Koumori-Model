import hashlib
import json

import pytest

from koumori.ml.frontend import save_json
from koumori.ml.split_audit import audit_splits, load_split_audit


def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()


def recording(name, split, group=None):
    return {"id": name, "media_sha256": digest(name), "audio_sha256": digest("audio:" + name),
            "source_group_id": group or name, "split": split, "relative_path": name + ".mp4",
            "mtime_ns": 10, "size_bytes": 100, "source_ass": [{"sha256": digest("ass:" + name)}],
            "source_group_evidence": "curated_previous_groups_and_verified_audio_overlap"}


def make_prepared(root, version, records):
    path = root / "prepared" / version
    save_json(path / "corpus.json", {"schema_version": 1, "recordings": records})
    return path


def test_incremental_reuses_historical_parent_but_requires_verified_exclusions(tmp_path):
    store = tmp_path / "artifacts"
    bad = recording("wrong", "train", "together")
    relative = recording("related", "train", "together")
    good = recording("clean", "train")
    old = make_prepared(store, "previous", [bad, relative, good])
    current = make_prepared(store, "next", [relative, good])
    with pytest.raises(ValueError, match="complete historical media"):
        audit_splits(old, current, tmp_path / "unsafe.json")

    entry = {"video_sha256": bad["media_sha256"]}
    policy = tmp_path / "data/quarantine.json"
    save_json(policy, {"schema_version": 1, "items": [entry]})
    with pytest.raises(ValueError, match="Quarantine changed"):
        audit_splits(old, current, tmp_path / "stale.json")

    identity = {"quarantine_sha256": hashlib.sha256(policy.read_bytes()).hexdigest()}
    save_json(current / "corpus.json", {"schema_version": 1, "recordings": [relative, good],
                                        "input_identity": identity})
    path = tmp_path / "audit.json"
    result = audit_splits(old, current, path)
    assert result["train_base"] == result["train_extended"] == ["clean"]
    assert result["excluded"] == ["related"]
    assert result["removed_by_quarantine"] == [bad["media_sha256"]]
    assert load_split_audit(old, current, path) == result

    save_json(policy, {"schema_version": 1, "items": []})
    with pytest.raises(ValueError, match="Quarantine changed"):
        load_split_audit(old, current, path)


def test_exposure_audit_separates_regression_from_unseen_validation_and_expands_exclusions(tmp_path):
    original = [recording("base", "train"), recording("validation", "validation"), recording("held", "test"),
                recording("seen", "train"), recording("moved", "validation"), recording("test", "train"),
                recording("project", "train", "together"), recording("related", "train", "together")]
    current = [recording("base", "train"), recording("validation", "validation"), recording("held", "train"),
               recording("seen", "validation"), recording("moved", "train"), recording("test", "test"),
               recording("project", "train"), recording("related", "train", "merged"),
               recording("more", "train", "merged"), recording("new", "train"), recording("fresh", "validation")]
    # A new extraction changed the WAV container and recording ID for the same source media.
    current[0].update(id="renamed", audio_sha256=digest("rewritten"))
    old = make_prepared(tmp_path, "one", original)
    new = make_prepared(tmp_path, "two", current)
    path = tmp_path / "out" / "audit.json"
    result = audit_splits(old, new, path, exclude=[digest("project"), "seen"])
    assert result["train_base"] == ["renamed"]
    assert result["train_extended"] == ["new", "renamed"]
    assert result["validation"] == ["fresh", "validation"]
    assert result["regression"] == ["fresh", "seen", "validation"]
    assert result["regression_previously_trained"] == ["seen"]
    assert result["excluded"] == ["more", "project", "related", "seen"]
    assert result["quarantined"] == ["held", "moved"]
    assert result["test"] == ["test"]
    assert result["independent_test_verified"] is False
    assert load_split_audit(old, new, path) == result
    assert audit_splits(old, new, path, exclude=["seen", digest("project")]) == result


def test_different_media_from_previous_holdout_does_not_become_new_training_data(tmp_path):
    old = make_prepared(tmp_path, "one", [recording("held", "test")])
    current = [recording("held", "train", "same-source"), recording("clip", "train", "same-source")]
    new = make_prepared(tmp_path, "two", current)
    report = audit_splits(old, new, tmp_path / "out.json")
    assert not report["train_extended"]
    assert report["quarantined"] == ["clip", "held"]


@pytest.mark.parametrize("kind", ["audio_sha256", "source_group_id"])
def test_current_leakage_across_splits_rejected(tmp_path, kind):
    old = make_prepared(tmp_path, "one", [recording("speech", "train")])
    current = [recording("speech", "train"), recording("duplicate", "test")]
    current[1][kind] = current[0][kind]
    new = make_prepared(tmp_path, "two", current)
    with pytest.raises(ValueError, match="crosses"):
        audit_splits(old, new, tmp_path / "audit.json")


def test_required_training_sources_cannot_override_a_historical_holdout(tmp_path):
    old = make_prepared(tmp_path, "one", [recording("held", "validation")])
    new = make_prepared(tmp_path, "two", [recording("held", "train")])
    save_json(tmp_path / "data/training-sources.json", {"schema_version": 1, "media_sha256": [digest("held")]})
    with pytest.raises(ValueError, match="historical holdout"):
        audit_splits(old, new, tmp_path / "audit.json")


def test_resplit_of_old_source_group_cannot_create_new_holdout(tmp_path):
    old = make_prepared(tmp_path, "one", [recording("a", "train", "same"), recording("b", "train", "same")])
    new = make_prepared(tmp_path, "two", [recording("a", "train"), recording("b", "validation")])
    with pytest.raises(ValueError, match="crosses"):
        audit_splits(old, new, tmp_path / "audit.json")


def test_unknown_exclusion_or_incomplete_fingerprint_audit_rejected(tmp_path):
    base = recording("a", "train")
    old = make_prepared(tmp_path, "one", [base])
    new = make_prepared(tmp_path, "two", [base])
    with pytest.raises(ValueError, match="Unknown exclusion"):
        audit_splits(old, new, tmp_path / "out.json", exclude=["typo"])
    base["source_group_evidence"] = "project_only_incomplete_audit"
    make_prepared(tmp_path, "two", [base])
    with pytest.raises(ValueError, match="fingerprint"):
        audit_splits(old, new, tmp_path / "out.json")


def test_load_recomputes_safe_pools_and_binds_labels_and_inputs(tmp_path):
    base = recording("a", "train")
    old = make_prepared(tmp_path, "one", [base])
    new = make_prepared(tmp_path, "two", [base, recording("test", "test")])
    path = tmp_path / "result.json"
    result = audit_splits(old, new, path)
    save_json(path, {**result, "train_extended": ["a", "test"]})
    with pytest.raises(ValueError, match="mismatch"):
        load_split_audit(old, new, path)
    with pytest.raises(ValueError, match="overwrite"):
        audit_splits(old, new, path)
    save_json(path, result)
    base["source_ass"][0]["sha256"] = digest("new-labels")
    make_prepared(tmp_path, "one", [base])
    with pytest.raises(ValueError, match="mismatch"):
        load_split_audit(old, new, path)


def test_incremental_audit_requires_the_same_audio_stream_as_the_current_fingerprint_pass(tmp_path):
    records = [dict(recording("live", "train"), audio_stream_index=3)]
    old = make_prepared(tmp_path, "old", records)
    new = make_prepared(tmp_path, "new", records)
    inventory = tmp_path / "corpora/new/data/inventory"
    fields = ("id", "size_bytes", "mtime_ns", "audio_stream_index")
    stamp = digest(json.dumps([{key: row[key] for key in fields} for row in records], sort_keys=True))
    save_json(inventory / "audio_overlap_links.json",
              {"algorithm": "spectral-overlap-v1", "inventory_signature": stamp, "links": []})
    save_json(inventory / "verified_audio_overlap_links.json", [])
    save_json(inventory / "rejected_audio_overlap_links.json", [])
    assert audit_splits(old, new, tmp_path / "audit.json")["train_extended"] == ["live"]
    records[0]["audio_stream_index"] = 1
    make_prepared(tmp_path, "new", records)
    with pytest.raises(ValueError, match="inventory"):
        audit_splits(old, new, tmp_path / "invalid.json")


def test_overlap_inventory_must_match_prepared_corpus_and_capture_verified_links(tmp_path):
    records = [recording("a", "train", "same"), recording("b", "train", "same")]
    old = make_prepared(tmp_path, "old", records)
    new = make_prepared(tmp_path, "new", records)
    inventory = tmp_path / "corpora" / "new" / "data" / "inventory"
    signature = digest(json.dumps([{k: row[k] for k in ("id", "size_bytes", "mtime_ns")} for row in records],
                                  sort_keys=True))
    link = {"left_recording_id": "a", "right_recording_id": "b"}
    save_json(inventory / "audio_overlap_links.json",
              {"algorithm": "spectral-overlap-v1", "inventory_signature": signature, "links": [link]})
    save_json(inventory / "verified_audio_overlap_links.json", [link])
    save_json(inventory / "rejected_audio_overlap_links.json", [])
    result = audit_splits(old, new, tmp_path / "out.json")
    assert result["fingerprints"]["prepared"]["verified"] == [link]
    records[0]["mtime_ns"] += 1
    make_prepared(tmp_path, "new", records)
    with pytest.raises(ValueError, match="inventory"):
        audit_splits(old, new, tmp_path / "other.json")
