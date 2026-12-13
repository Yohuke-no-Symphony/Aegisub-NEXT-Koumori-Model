import json
import sys

import pytest

from koumori.data.media import sha256_file
from koumori.data.quarantine import Quarantine, check_prepared
from koumori.ml import __main__ as ml
from koumori.ml.frontend import save_json


@pytest.mark.parametrize("data", [
    {"schema_version": 2, "items": []},
    {"schema_version": True, "items": []},
    {"schema_version": 1, "items": None},
    {"schema_version": 1, "items": [{"video_sha256": "a" * 12}]},
    {"schema_version": 1, "items": [{"video_sha256": "x" * 64}]},
    {"schema_version": 1, "items": [{"video_sha256": "a" * 64}] * 2},
    {"schema_version": 1, "items": [{"video_sha256": "a" * 64, "reason": []}]},
])
def test_invalid_quarantine_cannot_be_ignored(tmp_path, data):
    save_json(tmp_path / "data/quarantine.json", data)
    with pytest.raises(ValueError, match="quarantine.json"):
        Quarantine.read(tmp_path)


def test_full_but_unregistered_hash_is_not_silently_ignored(tmp_path):
    save_json(tmp_path / "data/quarantine.json", {"schema_version": 1, "items": [{"video_sha256": "a" * 64}]})
    with pytest.raises(ValueError, match="Unregistered"):
        Quarantine.read(tmp_path).check_registered({"a" * 63 + "b"})


@pytest.mark.parametrize("command", ["overfit", "train", "train-context"])
def test_cli_blocks_old_prepared_before_any_training_or_model_io(tmp_path, monkeypatch, command):
    prepared = tmp_path / "artifacts/prepared/base"
    output = tmp_path / "artifacts/runs/new"
    save_json(prepared / "corpus.json", {"recordings": [{"media_sha256": "a" * 64}]})
    check_prepared(prepared)
    save_json(tmp_path / "data/quarantine.json", {"schema_version": 1, "items": [{"video_sha256": "a" * 64}]})
    args = ["koumori", command, "--prepared", str(prepared), "--output", str(output)]
    if command == "train-context":
        args += ["--context-root", "context", "--initial-package", "acoustic", "--version", "new"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="Quarantined media"):
        ml.main()
    assert not output.exists()


def test_feature_preparation_carries_policy_and_blocks_stale_or_contaminated_inputs(tmp_path, monkeypatch):
    root = tmp_path / "artifacts/corpora/clean"
    prepared = tmp_path / "artifacts/prepared/clean"
    policy_path = tmp_path / "data/quarantine.json"
    held = {"video_sha256": "b" * 64}
    save_json(policy_path, {"schema_version": 1, "items": [held]})
    quarantine = Quarantine.read(tmp_path)
    monkeypatch.setattr(sys, "argv", ["koumori", "prepare", "--root", str(root), "--recordings", "records",
                                      "--segments", "segments", "--output", str(prepared)])
    monkeypatch.setattr(ml, "load_corpus", lambda *_: [{"capacity": 3, "media_sha256": "a" * 64}])
    monkeypatch.setattr(ml, "prepare_features", lambda *_: {})
    with pytest.raises(ValueError, match="Quarantine changed"):
        ml.main()
    assert not prepared.exists()
    save_json(root / "artifacts/reports/corpus_summary.json", quarantine.metadata())
    ml.main()
    check_prepared(prepared)
    path = prepared / "corpus.json"
    corpus = json.loads(path.read_bytes())
    assert corpus["input_identity"]["quarantine_sha256"] == sha256_file(policy_path)
    assert corpus["quarantined"] == [held]
    save_json(path, dict(corpus, recordings=[{"media_sha256": "b" * 64}]))
    with pytest.raises(ValueError, match="Quarantined media"):
        check_prepared(prepared)
    save_json(path, dict(corpus, recordings=[{"media_sha256": None}]))
    with pytest.raises(ValueError, match="Missing complete"):
        check_prepared(prepared)
    save_json(path, corpus)
    policy_path.unlink()
    with pytest.raises(ValueError, match="Quarantine changed"):
        check_prepared(prepared)
