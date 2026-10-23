import copy
import hashlib
import json
import shutil
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch

from koumori.ml import contextual_calibration as module
from koumori.ml import refinement_calibration
from koumori.ml.contextual_model import ContextualTimingModel
from koumori.ml.decoder import make_decoder
from koumori.ml.feedback import feedback_report
from koumori.ml.frontend import make_frontend, save_json
from koumori.ml.refinement_calibration import calibrate_generation_outputs, generation_report
from koumori.ml.selection import refinement_is_eligible, refinement_rank, refinement_summary


def edge_fixture():
    outputs = []
    for split in ("train", "validation"):
        record = {"id": split, "split": split, "source_group_id": split, "duration_seconds": 4,
                  "domain": "speech", "known_ranges": [{"start": 0, "end": 4}],
                  "segments": [{"id": "sentence", "start": 1, "end": 3, "slot": 0, "domain": "speech"}]}
        values = np.zeros((400, 1, 3), dtype=np.float32)
        values[80:100, 0, 0] = 0.6
        values[100:301, 0, 0] = 0.9
        values[100, 0, 1] = 0.48
        values[180, 0, 1] = 0.42
        values[300, 0, 2] = 0.35
        values[180, 0, 2] = 0.28
        outputs.append((record, values))
    baseline = {"segment_f1_50ms": 0.3, "mean_iou": 0.5,
                "domains": {"speech": {"segment_f1_50ms": 0.3, "mean_iou": 0.5}}}
    for edge in ("start", "end"):
        baseline.update({edge + "_precision": 0.8, edge + "_recall": 0.8, edge + "_f1": 0.8, edge + "_candidates": 1})
    request = {"recording_id": "train", "segment_id": "sentence"}
    spec = {"segments": [request], "acceptance": {"whole_sentence_segments": [request],
                                                  "snap_segments": [request], "distinct_sentence_pairs": []}}
    return outputs[1:], outputs[:1], make_decoder(), baseline, spec


def test_independent_edge_selection_matches_exhaustive_joint_grid_despite_initial_other_edge_and_generation_failures(monkeypatch):
    validation, feedback, decoder, baseline, spec = edge_fixture()
    small_grid = {"coverageThreshold": [0.5, 0.7], "startThreshold": [0.4, 0.6], "endThreshold": [0.25, 0.5]}
    monkeypatch.setattr(refinement_calibration, "GENERATION_GRID", small_grid)
    assert not feedback_report(feedback, decoder, spec)["passed"]
    before = copy.deepcopy(decoder)
    selected, snap_audit = module.calibrate_snap_outputs(validation, feedback, decoder, baseline, spec)
    assert decoder == before
    assert snap_audit["eligible"]
    assert selected["profiles"]["default"]["snapStartThreshold"] == 0.45
    assert selected["profiles"]["default"]["snapEndThreshold"] == 0.35
    assert selected["profiles"]["speech"] == before["profiles"]["speech"]
    gate = lambda candidate: feedback_report(feedback, candidate, spec)
    chosen, report, audit = calibrate_generation_outputs(validation, selected, baseline, candidate_gate=gate)
    assert audit["selected_eligible"]
    assert gate(chosen)["passed"]
    assert refinement_summary(generation_report(validation, decoder))["start_recall"] == 0
    assert refinement_summary(report)["start_recall"] == 1
    exhaustive = []
    for start, end in product(module.SNAP_GRID["start"], module.SNAP_GRID["end"]):
        candidate = copy.deepcopy(decoder)
        candidate["profiles"]["default"].update(snapStartThreshold=start, snapEndThreshold=end)
        _, measured, observed = calibrate_generation_outputs(validation, candidate, baseline, candidate_gate=gate)
        if observed["selected_eligible"]:
            exhaustive.append(refinement_rank(refinement_summary(measured)))
    assert refinement_rank(refinement_summary(report)) == max(exhaustive)


@pytest.mark.parametrize("split", ["train", "test"])
def test_snap_calibration_refuses_nonvalidation_outputs_before_metrics_or_prediction(monkeypatch, split):
    validation, feedback, decoder, baseline, spec = edge_fixture()
    validation[0][0]["split"] = split
    monkeypatch.setattr("koumori.ml.contextual_snap._edge_summary",
                        lambda *args: pytest.fail("split guard must precede metrics"))
    with pytest.raises(ValueError, match="validation"):
        module.calibrate_snap_outputs(validation, feedback, decoder, baseline, spec)


@pytest.mark.parametrize("fault", [None, "probability", "raw", "domain", "feedback"])
def test_final_ort_helper_enforces_actual_probabilities_global_domain_and_feedback_guards(tmp_path, monkeypatch, fault):
    validation, feedback, decoder, baseline, spec = edge_fixture()
    decoder["profiles"]["default"].update(coverageThreshold=0.7, startThreshold=0.6, endThreshold=0.5,
                                           snapStartThreshold=0.45, snapEndThreshold=0.35)
    if fault == "raw":
        validation[0][1][300, 0, 2] = 0
    elif fault == "domain":
        singing_record, singing_values = copy.deepcopy(validation[0])
        singing_record.update(id="singing", domain="singing")
        singing_record["segments"][0]["domain"] = "singing"
        validation.append((singing_record, singing_values))
        validation[0][1][:, 0, 0] = 0
        baseline["mean_iou"] = 0.4
        baseline["domains"]["singing"] = {"segment_f1_50ms": 0.3, "mean_iou": 0.5}
    elif fault == "feedback":
        feedback[0][1][180, 0, 1] = 0.46
        feedback[0][1][180, 0, 2] = 0.36
    outputs = [*validation, *feedback]
    expected = copy.deepcopy(outputs)
    if fault == "probability":
        expected[0][1][0, 0, 0] = 0.01
    actual = {record["id"]: values for record, values in outputs}
    monkeypatch.setattr(module.ort, "InferenceSession", lambda *args, **kwargs: object())
    monkeypatch.setattr(module, "_predict_ort", lambda session, record, *args: actual[record["id"]])
    if fault == "probability":
        with pytest.raises(ValueError, match="probabilities differ"):
            module._verify_ort(tmp_path, [record for record, _ in outputs], {}, decoder, baseline, spec, 1, expected)
        return
    report, checked, audit = module._verify_ort(tmp_path, [record for record, _ in outputs], {}, decoder, baseline, spec, 1, expected)
    assert audit["passed"] is (fault is None)
    if fault == "domain":
        summary = refinement_summary(report)
        assert refinement_is_eligible({key: value for key, value in summary.items() if key != "domains"},
                                       {key: value for key, value in baseline.items() if key != "domains"})
        assert not refinement_is_eligible(summary, baseline)
        assert checked["passed"]
    if fault == "feedback":
        assert refinement_is_eligible(refinement_summary(report), baseline)
        assert not checked["passed"]


def validation_report(f1=0.5, candidates=10):
    return {"macro_f1_50ms": f1, "recordings": [{"metrics": {"mean_iou": 0.8}, "raw_snap": {
        edge: {"reference_count": 10, "candidate_count": candidates, "matches_50ms": 8}
        for edge in ("start", "end")}}], "domain_recordings": [
            {"domain": domain, "metrics": {"f1_50ms": f1, "mean_iou": 0.8}} for domain in ("speech", "singing")]}


@pytest.mark.parametrize("quality_passed", [True, False])
def test_final_ort_cannot_bypass_actual_quality_or_omit_parent_feedback(tmp_path, monkeypatch, quality_passed):
    validation, feedback, decoder, baseline, spec = edge_fixture()
    decoder["profiles"]["default"].update(coverageThreshold=0.7, startThreshold=0.6, endThreshold=0.5,
                                           snapStartThreshold=0.45, snapEndThreshold=0.35)
    outputs = [*validation, *feedback]
    actual = {record["id"]: values for record, values in outputs}
    monkeypatch.setattr(module.ort, "InferenceSession", lambda *args, **kwargs: object())
    monkeypatch.setattr(module, "_predict_ort", lambda session, record, *args: actual[record["id"]])
    calls = []

    def compare(parent, candidate, parent_decoder, candidate_decoder, **kwargs):
        assert parent is validation
        assert parent_decoder is decoder
        assert kwargs["baseline_feedback_outputs"] is feedback
        assert [record["split"] for record, _ in kwargs["candidate_feedback_outputs"]] == ["train"]
        calls.append(True)
        return {"eligible": quality_passed, "gates": {"actual_snap": quality_passed}}

    monkeypatch.setattr("koumori.ml.candidate_comparison.compare_candidate_outputs", compare)
    _, checked, proof = module._verify_ort(
        tmp_path, [record for record, _ in outputs], {}, decoder, baseline, spec, 1, outputs,
        quality_baseline=validation, quality_decoder=decoder, quality_baseline_feedback=feedback)
    assert checked["passed"]
    assert calls == [True]
    assert proof["passed"] is quality_passed
    assert proof["actual_quality_comparison"]["eligible"] is quality_passed


def snapshot_hash(directory):
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def setup_run(tmp_path, monkeypatch, *, epochs=(1,), ort_passed=True):
    prepared, context, parent, source, output = (tmp_path / name for name in ("prepared", "context", "parent", "source", "output"))
    prepared.mkdir()
    context.mkdir()
    source.mkdir()
    (source / "epochs").mkdir()
    snapshot = source / "source-snapshot"
    snapshot.mkdir()
    for path in Path(module.__file__).parent.glob("*.py"):
        shutil.copyfile(path, snapshot / path.name)
    frontend = make_frontend()
    save_json(prepared / "frontend.json", frontend)
    records = []
    for split in ("train", "validation"):
        features = prepared / (split + ".npy")
        latent = context / (split + ".npy")
        np.save(features, np.zeros((400, 82), dtype=np.float32))
        np.save(latent, np.zeros((1, 768, 512), dtype=np.float32))
        records.append({"id": split, "split": split, "source_group_id": split, "frame_count": 400, "capacity": 1,
                        "duration_seconds": 4, "domain": "speech", "known_ranges": [{"start": 0, "end": 4}],
                        "segments": [{"id": "sentence", "start": 1, "end": 3, "slot": 0, "domain": "speech"}],
                        "features_path": str(features), "context_features_path": str(latent),
                        "context_features_sha256": module.file_hash(latent), "context_shape": [1, 768, 512],
                        "context_dtype": "float32", "context_identity": {"fixture": True}})
    corpus = {"recordings": [*records, {"id": "test", "split": "test", "features_path": "/missing/test.npy"}]}
    save_json(prepared / "corpus.json", corpus)
    acceptance = tmp_path / "feedback.json"
    acceptance.write_text("immutable reviewed policy")
    spec = {"acceptance": {"whole_sentence_segments": [{"recording_id": "train", "segment_id": "sentence"}]}}

    def feedback_identity():
        return {"recording_ids": ["train"], "manifest_sha256": module.file_hash(acceptance),
                "corpus_sha256": module.file_hash(prepared / "corpus.json"), "acceptance": spec["acceptance"],
                "policy": {"milliseconds": 50}}

    events = {"predicts": 0, "exports": 0, "ort_verifications": 0, "splits": []}
    model = ContextualTimingModel(3, width=2, context_width=2)
    initial = {key: torch.zeros_like(value) for key, value in model.local.state_dict().items()}
    model.initialize_local(initial)
    initialization = {"modelId": "parent", "modelSha256": "p" * 64, "decoder": make_decoder()}
    context_identity = {"corpus": "immutable-fixture", "encoder_sha256": "e" * 64, "encoder_frontend_sha256": "f" * 64}
    configuration = {"architecture": module.ARCHITECTURE, "purpose": "validation_only_contextual_training",
                     "model_version": "source-version", "encoder_frozen": True, "parent_acoustics_frozen": True,
                     "slots": 3, "context_width": 2, "seed": 17, "initialization": initialization,
                     "context_identity": context_identity, "feedback_acceptance": feedback_identity(),
                     "source_code_sha256": snapshot_hash(snapshot)}
    save_json(source / "configuration.json", configuration)
    config_sha = module.file_hash(source / "configuration.json")
    for epoch in epochs:
        with torch.no_grad():
            model.correction.bias.fill_(epoch)
        torch.save({"configuration_sha256": config_sha, "epoch": epoch, "model": model.state_dict()},
                   source / f"epochs/epoch-{epoch}.pt")
    torch.save({"configuration_sha256": config_sha, "epoch": max(epochs) - 1}, source / "last.pt")
    save_json(source / "parent-validation.json", validation_report())
    baseline = refinement_summary(validation_report())
    save_json(source / "contextual-summary.json", {"status": "parent_retained", "model_version": "source-version", "baseline": baseline})
    monkeypatch.setattr(module, "ContextualTimingModel", lambda slots, context_width: ContextualTimingModel(slots, width=2, context_width=2))
    monkeypatch.setattr(module, "load_contextual_corpus", lambda *args: (corpus, records, frontend, context_identity))
    monkeypatch.setattr(module, "load_initial_weights", lambda *args: (initial, copy.deepcopy(initialization)))
    monkeypatch.setattr(module, "load_feedback_spec", lambda *args: (spec, feedback_identity()))
    monkeypatch.setattr(module, "source_hash", lambda: "new-calibration-source-identity")

    def predict(model, record, frontend, device):
        events["predicts"] += 1
        events["splits"].append(record["split"])
        return np.full((400, 3, 3), float(model.correction.bias[0].detach()) / 10, dtype=np.float32)

    def report(outputs, *args):
        return validation_report(0.6, 8) if float(outputs[0][1][0, 0, 0]) else validation_report()

    def feedback(*args):
        return {"passed": True, "snaps": [{"start": {"passed": True}, "end": {"passed": True}}]}

    def snap(outputs, feedback_outputs, decoder, baseline, spec):
        candidate = copy.deepcopy(decoder)
        candidate["profiles"]["default"].update(snapStartThreshold=0.5, snapEndThreshold=0.3)
        return candidate, {"eligible": True}

    def generation(outputs, decoder, baseline, *, candidate_gate):
        return decoder, report(outputs), {"selected_eligible": candidate_gate(decoder)["passed"],
                                          "selected_thresholds": {key: decoder["profiles"]["default"][key]
                                                                  for key in module.GENERATION_GRID}}

    def export(model, frontend, decoder, encoder, destination, model_id, training, **kwargs):
        events["exports"] += 1
        destination.mkdir()
        save_json(destination / "frontend.json", frontend)
        save_json(destination / "decoder.json", decoder)
        (destination / "model.onnx").write_bytes(b"fixture head")
        (destination / "encoder.onnx").write_bytes(b"fixture encoder")
        (destination / "encoder-frontend.json").write_text("{}")
        (destination / "WHISPER-LICENSE.txt").write_text("MIT fixture")
        manifest = {"schemaVersion": 2, "training": training}
        for prefix, filename in {"model": "model.onnx", "frontend": "frontend.json", "decoder": "decoder.json",
                                 "encoder": "encoder.onnx", "encoderFrontend": "encoder-frontend.json", "encoderLicense": "WHISPER-LICENSE.txt"}.items():
            manifest[prefix + "File"] = filename
            manifest[prefix + "Sha256"] = module.file_hash(destination / filename)
        save_json(destination / "manifest.json", manifest)

    def verify(package, selected_records, frontend, decoder, baseline, spec, slots, outputs):
        events["ort_verifications"] += 1
        checked = report(outputs)
        return checked, feedback(), {"passed": ort_passed, "summary": refinement_summary(checked)}

    monkeypatch.setattr(module, "predict_contextual_recording", predict)
    monkeypatch.setattr(module, "generation_report", report)
    monkeypatch.setattr(module, "feedback_report", feedback)
    monkeypatch.setattr(module, "calibrate_snap_outputs", snap)
    monkeypatch.setattr(module, "calibrate_generation_outputs", generation)
    monkeypatch.setattr(module, "export_contextual_package", export)
    monkeypatch.setattr(module, "_verify_ort", verify)
    return {"prepared": prepared, "context_root": context, "initial_package": parent, "source_run": source,
            "output": output, "version": "calibration-version", "acceptance_manifest": acceptance}, events, records, configuration


def test_completed_calibration_reuses_all_proofs_without_prediction_export_or_any_artifact_rewrite(tmp_path, monkeypatch):
    args, events, _, _ = setup_run(tmp_path, monkeypatch)
    result = module.calibrate_contextual_run(**args)
    assert result["status"] == "validation_improved"
    assert result["selected_epoch"] == 1
    assert result["ort_verified"]
    assert events["splits"] == ["validation", "validation", "train"]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_ino)
              for path in args["output"].rglob("*") if path.is_file()}
    counts = events.copy()
    reused = module.calibrate_contextual_run(**args)
    assert reused == result
    assert events == counts
    assert all((path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_ino) == identity for path, identity in before.items())
    assert json.loads((args["source_run"] / "contextual-summary.json").read_text())["status"] == "parent_retained"


@pytest.mark.parametrize("fault", ["epoch_hash", "epoch_number", "nonfinite", "dtype", "zero_head", "frozen_local", "snapshot", "current_source", "missing_epoch", "feedback", "context", "test_split"])
def test_changed_lineage_or_held_out_input_fails_before_any_prediction(tmp_path, monkeypatch, fault):
    args, events, records, configuration = setup_run(tmp_path, monkeypatch, epochs=(1, 2))
    source = args["source_run"]
    path = source / "epochs/epoch-1.pt"
    checkpoint = torch.load(path, weights_only=True)
    if fault == "epoch_hash":
        checkpoint["configuration_sha256"] = "0" * 64
    elif fault == "epoch_number":
        checkpoint["epoch"] = 99
    elif fault == "nonfinite":
        checkpoint["model"]["correction.bias"][0] = torch.nan
    elif fault == "dtype":
        checkpoint["model"]["correction.bias"] = checkpoint["model"]["correction.bias"].half()
    elif fault == "zero_head":
        checkpoint["model"]["correction.weight"].zero_()
        checkpoint["model"]["correction.bias"].zero_()
    elif fault == "frozen_local":
        checkpoint["model"]["local.output.bias"][0] = 4
    elif fault in ("snapshot", "current_source"):
        snapshot_file = source / "source-snapshot/contextual_model.py"
        snapshot_file.write_text(snapshot_file.read_text() + "\n# Changed snapshot\n")
        if fault == "current_source":
            configuration["source_code_sha256"] = snapshot_hash(source / "source-snapshot")
            save_json(source / "configuration.json", configuration)
    elif fault == "missing_epoch":
        (source / "epochs/epoch-2.pt").unlink()
    elif fault == "feedback":
        args["acceptance_manifest"].write_text("changed feedback")
    elif fault == "context":
        monkeypatch.setattr(module, "load_contextual_corpus", lambda *unused:
                            ({"recordings": records}, records, make_frontend(), {"corpus": "changed"}))
    else:
        records[0]["split"] = "test"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError):
        module.calibrate_contextual_run(**args)
    assert events["predicts"] == events["exports"] == 0


@pytest.mark.parametrize("filename", ["package/model.onnx", "package/manifest.json", "selected-ort-feedback.json", "ort-verification.json"])
def test_completed_calibration_refuses_corrupted_payload_or_proof_without_recomputing(tmp_path, monkeypatch, filename):
    args, events, _, _ = setup_run(tmp_path, monkeypatch)
    module.calibrate_contextual_run(**args)
    path = args["output"] / filename
    path.write_bytes(path.read_bytes() + b"changed")
    before = events.copy()
    with pytest.raises(ValueError, match="changed"):
        module.calibrate_contextual_run(**args)
    assert events == before


@pytest.mark.parametrize("metric", module.REFINEMENT_GUARDS)
def test_none_of_the_eight_original_guards_can_be_bypassed_by_an_eligible_generation_audit(tmp_path, monkeypatch, metric):
    args, events, _, _ = setup_run(tmp_path, monkeypatch)
    baseline = refinement_summary(validation_report())
    original_summary = module.refinement_summary

    def changed(report):
        result = original_summary(report)
        if report["macro_f1_50ms"] > 0.5:
            result[metric] = baseline[metric] - 0.1
        return result

    monkeypatch.setattr(module, "refinement_summary", changed)
    result = module.calibrate_contextual_run(**args)
    assert result["status"] == "parent_retained"
    assert result["selected_epoch"] == 0
    assert events["exports"] == 0


@pytest.mark.parametrize("domain", ["speech", "singing"])
def test_domain_regression_blocks_a_global_improvement(tmp_path, monkeypatch, domain):
    args, events, _, _ = setup_run(tmp_path, monkeypatch)
    original = module.refinement_summary

    def changed(report):
        result = original(report)
        if report["macro_f1_50ms"] > 0.5:
            result["domains"][domain]["mean_iou"] = 0.7
        return result

    monkeypatch.setattr(module, "refinement_summary", changed)
    assert module.calibrate_contextual_run(**args)["status"] == "parent_retained"
    assert events["exports"] == 0


@pytest.mark.parametrize("native_failure", [False, True])
def test_failed_final_ort_verification_quarantines_provisional_package_and_restores_parent(tmp_path, monkeypatch, native_failure):
    args, _, _, _ = setup_run(tmp_path, monkeypatch, ort_passed=False)
    if native_failure:
        def fail(*unused):
            raise module.Fail("synthetic native ORT failure")
        monkeypatch.setattr(module, "_verify_ort", fail)
    result = module.calibrate_contextual_run(**args)
    assert result["status"] == "parent_retained"
    assert result["selected_epoch"] == 0
    assert not (args["output"] / "package").exists()
    assert (args["output"] / "rejected-package-ort/manifest.json").exists()
    assert not json.loads((args["output"] / "ort-verification.json").read_text())["passed"]
    assert torch.count_nonzero(torch.load(args["output"] / "best.pt", weights_only=True)["correction.bias"]) == 0


def test_whole_or_distinct_feedback_failure_cannot_be_ignored_after_snap_selection(tmp_path, monkeypatch):
    args, events, _, _ = setup_run(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "feedback_report", lambda *unused: {"passed": False, "snaps": []})
    assert module.calibrate_contextual_run(**args)["status"] == "parent_retained"
    assert events["exports"] == 0
