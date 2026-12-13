import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from koumori.ml import __main__, generation_cli
from koumori.ml.frontend import make_frontend
from koumori.ml.generation_candidate import check_frozen_files, frozen_selection, score_local
from koumori.ml.generation_inputs import GenerationSources, check_cache, verified_frontend
from koumori.ml.generation_training import _gate


def test_cross_corpus_normalization_only():
    old, new = make_frontend(), make_frontend()
    new["normalizationMean"][2] = .3
    assert verified_frontend(old, new) is old
    new["hopSamples"] = 80
    with pytest.raises(ValueError, match="feature"):
        verified_frontend(old, new)
    old["normalizationStd"][2] = 0
    with pytest.raises(ValueError, match="normalization"):
        verified_frontend(old, old)


def test_refuse_mutation_inside_a_parent(tmp_path):
    parent = tmp_path / "source"
    sources = GenerationSources(*([parent] * 7))
    with pytest.raises(ValueError, match="separate"):
        sources.protect(parent / "run")
    (tmp_path / "existing").mkdir()
    with pytest.raises(ValueError, match="fresh"):
        sources.protect(tmp_path / "existing")


def test_bad_cache_before_refinement(tmp_path):
    path = tmp_path / "features.npy"
    record = {"features_path": str(path), "frame_count": 2, "audio_frame_count": 161}
    np.save(path, np.zeros((2, 82), dtype=np.float32))
    assert len(check_cache(record)) == 64
    np.save(path, np.full((2, 82), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="feature"):
        check_cache(record)


def test_candidate_requires_complete_replication_and_does_not_promote_diagnostic():
    diagnostic = {"epoch": 3, "eligible": False,
                  "summary": {"segment_f1_50ms": .5, "start_f1": .1, "end_f1": .2, "mean_iou": .8}}
    rows = [{"arm": arm, "seed": 17, "selected": None, "best_diagnostic": diagnostic}
            for arm in ("B1", "B2", "C1", "C2")]
    assert frozen_selection(rows) == (rows[0], diagnostic, False)
    rows[1]["selected"] = {**diagnostic, "eligible": True}
    assert not frozen_selection(rows)[2]
    rows.extend([{**rows[1], "seed": seed} for seed in (29, 43)])
    assert frozen_selection(rows) == (rows[1], rows[1]["selected"], True)
    rows[-1]["seed"] = 29
    with pytest.raises(ValueError, match="replica"):
        frozen_selection(rows)


@pytest.mark.parametrize(("replicated", "development", "regression", "exported"), [
    (False, True, True, False),
    (True, False, True, False),
    (True, True, False, False),
    (True, True, True, True),
])
def test_candidate_export_requires_all_checks_and_never_installs(
        tmp_path, monkeypatch, replicated, development, regression, exported):
    from koumori.ml import generation_candidate as candidate

    run, output = tmp_path / "run", tmp_path / "verification"
    run.mkdir()
    sources = {key: str(tmp_path / key) for key in GenerationSources.__annotations__}
    (run / "lineage.json").write_text(json.dumps({"sources": sources}))
    dev, historical, reviewed = ({"id": name} for name in ("dev", "historical", "reviewed"))
    manifest = {"training": {"qualityAcceptance": {"status": "not_met"}}, "generationSnapExport": {},
                "modelSha256": "new", "snapModelSha256": "frozen"}

    def stage_generation(run, sources, stage, version):
        stage.mkdir()
        (stage / "model.onnx").write_bytes(b"validation")
        split = {"regression_previously_trained": ["historical"]}
        return SimpleNamespace(slots=3), {}, [dev], {}, split, {"replicated": replicated}

    def verify(sources, stage, model, records, frontend):
        rows = [(record, None) for record in records]
        return rows, rows, rows, {"dev": 1e-7}, manifest

    def compare(outputs, decoder, spec=None, feedback=None):
        if spec is None:
            assert [record for record, _ in outputs[0]] == [dev]
            return {"eligible": development}
        assert [record for record, _ in outputs[0]] == [dev, historical]
        assert [record for record, _ in feedback[0]] == [reviewed]
        return {"eligible": regression}

    monkeypatch.setattr(candidate, "stage_generation", stage_generation)
    monkeypatch.setattr(candidate, "_historical_sets", lambda *args: ([dev, historical], [reviewed], {}, {}))
    monkeypatch.setattr(candidate, "_verify", verify)
    monkeypatch.setattr(candidate, "_compare", compare)
    monkeypatch.setattr(candidate, "generation_snap_report", lambda *args: {})
    monkeypatch.setattr(candidate, "score_local", lambda *args: {})
    monkeypatch.setattr(candidate, "_package_snapshot", lambda *args: ({}, {}))
    monkeypatch.setattr(candidate, "check_frozen_files", lambda *args: None)
    result = candidate.build_generation_candidate(
        run, tmp_path / "old-context", tmp_path / "review.json", output, version="candidate")
    assert result == json.loads((output / "verification.json").read_bytes())
    assert not result["installed"] and not result["independent_quality_acceptance"]
    assert not Path(sources["deployed"]).exists()
    assert not list(output.glob(".verification-*"))
    assert (output / "package").exists() is exported
    if exported:
        assert result["status"] == "validation_candidate"
        saved = json.loads((output / "package/manifest.json").read_bytes())
        assert saved["generationSnapExport"]["fullValidationVerified"]
        assert saved["training"]["qualityAcceptance"]["status"] == "not_met"
    else:
        assert result["status"] == "parent_retained"
        assert not list(output.rglob("*.onnx"))


@pytest.mark.parametrize("filename", ["frontend.json", "encoder-frontend.json", "encoder.onnx",
                                       "snap-model.onnx", "decoder.json", "WHISPER-LICENSE.txt"])
def test_only_generation_and_metadata_can_change(filename):
    active = {key: "x" for key in ["frontend.json", "encoder-frontend.json", "encoder.onnx", "snap-model.onnx",
                                  "decoder.json", "WHISPER-LICENSE.txt", "manifest.json", "model.onnx"]}
    update = {**active, "model.onnx": "y", "manifest.json": "y"}
    check_frozen_files(active, update)
    with pytest.raises(ValueError, match="frozen"):
        check_frozen_files(active, {**update, filename: "other"})


def test_local_scoring_excludes_predictions_outside_known_ranges():
    from koumori.ml.decoder import make_decoder

    probs = np.zeros((300, 3, 3), dtype=np.float32)
    probs[10:70, 0, 0] = 1
    probs[110:170, 0, 0] = 1
    record = {"id": "test-item", "duration_seconds": 3, "split": "validation", "domain": "speech",
              "known_ranges": [{"start": 0., "end": 1.}], "segments": [{"start": .1, "end": .7}]}
    result = score_local([(record, probs)], make_decoder())
    assert result["default"]["macro_f1_50ms"] == result["local"]["macro_f1_50ms"] == 1
    with pytest.raises(ValueError, match="validation"):
        score_local([({**record, "split": "test"}, probs)], make_decoder())


def test_no_improvement_can_hide_large_per_recording_drop():
    raw = {"reference_count": 10, "candidate_count": 10, "matches_50ms": 5}
    report = {"macro_f1_50ms": .5,
              "recordings": [{"recording_id": key, "metrics": {"mean_iou": .5},
                              "raw_snap": {"start": raw, "end": raw}} for key in ("first", "second")]}
    new = copy.deepcopy(report)
    new["macro_f1_50ms"] = .6
    new["recordings"][0]["metrics"]["mean_iou"] = .45
    new["recordings"][1]["metrics"]["mean_iou"] = .65
    assert not _gate(new, report)


def test_cli_uses_same_defaults_for_each_arm(monkeypatch, tmp_path, capsys):
    def train(sources, output, **kwargs):
        assert sources.previous == Path("previous")
        assert kwargs == {"device": "mps", "epochs": 12, "epoch_samples": 2048}
        return {"status": "parent_retained", "winner": None, "replicated": False}
    monkeypatch.setattr(generation_cli, "refine_generation", train)
    args = ["koumori ml", "refine-generation", "--output", str(tmp_path)]
    for key in GenerationSources.__annotations__:
        args.extend(["--" + key.replace("_", "-"), key])
    monkeypatch.setattr(sys, "argv", args)
    __main__.main()
    assert json.loads(capsys.readouterr().out)["status"] == "parent_retained"


def test_legacy_feedback_only_permits_explicitly_excluded_test_sources():
    from koumori.ml.generation_candidate import feedback_exposure

    split = {"test": ["new"], "excluded": [], "exposure": [
        {"id": "renamed", "previous_id": "original", "joint_group_id": "shared"},
        {"id": "new", "previous_id": None, "joint_group_id": "shared"}]}
    with pytest.raises(ValueError, match="protected test"):
        feedback_exposure({"original"}, split)
    split["excluded"] = ["renamed", "new"]
    proof = feedback_exposure({"original"}, split)
    assert proof["current_test_sources"] == ["new"]
    assert proof["engineering_sources"] == ["new", "renamed"]
    assert not proof["independent_evidence"] and not proof["current_test_features_read"]


def test_audit_and_comparison_cli_preserve_repeated_arguments(monkeypatch, capsys):
    from koumori.ml import generation_comparison

    def audit(old, new, output, *, exclude):
        assert (old, new, output) == tuple(map(Path, ("old", "new", "out")))
        assert exclude == ["first", "second"]
        return {k: [] for k in ("train_base", "train_extended", "validation", "regression", "excluded")}

    def compare(packages, audio, reference, output):
        assert packages == [Path("one"), Path("two")]
        assert audio == [Path("x"), Path("x")] and reference == [Path("acoustic"), Path("editorial")]
        return {"ok": True}

    monkeypatch.setattr(generation_cli, "audit_splits", audit)
    monkeypatch.setattr(generation_comparison, "compare_generation", compare)
    monkeypatch.setattr(sys, "argv", ["ml", "audit-splits", "--previous", "old", "--prepared", "new",
                                       "--output", "out", "--exclude", "first", "--exclude", "second"])
    __main__.main()
    assert json.loads(capsys.readouterr().out)["excluded"] == 0
    monkeypatch.setattr(sys, "argv", ["ml", "compare-generation", "--package", "one", "--package", "two",
                                       "--output", "out", "--audio", "x", "--audio", "x",
                                       "--reference", "acoustic", "--reference", "editorial"])
    __main__.main()
    assert json.loads(capsys.readouterr().out)["ok"]
