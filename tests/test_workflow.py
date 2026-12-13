import json
import shutil
from pathlib import Path

import pytest

from koumori import workflow
from koumori.data import export_segments
from koumori.data.media import sha256_file
from koumori.ml.frontend import save_json
from koumori.ml.speech_encoder import CHECKPOINT_SHA256


@pytest.fixture
def analysis_case(tmp_path, monkeypatch):
    root = tmp_path / "project"
    source = root / "data/source"
    config = root / "configs/corpus.json"
    config.parent.mkdir(parents=True)
    save_json(config, {"source_root": "../data/source", "source_manifest": "../data/source-manifest.json",
                       "source_provenance_root": "..", "workers": 1, "minimum_holdout_groups": 5})
    items, media = [], []
    for index in range(4):
        directory = source / f"nano/title-{index}"
        directory.mkdir(parents=True)
        video, ass = directory / "clip.mp4", directory / "clip.ass"
        video.write_bytes(f"synthetic-video-{index}".encode())
        ass.write_text("[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                       "Dialogue: 0,0:00:01.00,0:00:02.00,Speech,,0,0,0,,checked first\n"
                       "Dialogue: 0,0:00:03.50,0:00:04.00,Speech,,0,0,0,,unchecked\n"
                       "Dialogue: 0,0:00:06.00,0:00:07.00,Speech,,0,0,0,,checked last\n")
        items.append({"ass_path": ass.relative_to(source).as_posix(), "video_path": video.relative_to(source).as_posix(),
                      "ass_sha256": sha256_file(ass), "video_sha256": sha256_file(video), "label_quality": "checked_gold",
                      "duration_seconds": 10., "audio_stream_index": 1, "completeness": "partial",
                      "known_ranges": [{"start": 0., "end": 3.}, {"start": 5., "end": 10.}],
                      "unknown_ranges": [{"start": 3., "end": 5.}], "merge_method": "single_checked_source",
                      "source_ass_documents": [{"source_ass": f"original-{index}.ass", "sha256": sha256_file(ass)}]})
        media.append({"media_path": str(video), "duration_seconds": 10., "audio_stream_index": 1})
    save_json(root / "data/source-manifest.json", {"schema_version": 2, "status": "complete", "items": items})

    def inspect(source, cache, workers, audio_streams, excluded):
        active = [record for record in media if Path(record["media_path"]) not in excluded]
        assert all(audio_streams[Path(record["media_path"])] == record["audio_stream_index"] for record in active)
        save_json(cache, active)
        return active

    monkeypatch.setattr(workflow, "inventory_media", inspect)
    return root, config, root / "artifacts/analyses/check"


def test_analysis_handles_small_corpora_and_preserves_partial_editorial_coverage(analysis_case):
    root, config, output = analysis_case
    result = workflow.analyze_corpus(root, config, output)
    assert result["valid"] and result["pair_count"] == result["partial_pairs"] == 4
    assert result["known_seconds"] == 32
    assert sum(row["within_checked_coverage"] for row in result["recordings"]) == 8
    assert sum(row["outside_checked_coverage"] for row in result["recordings"]) == 4
    assert not any(result[key] for key in ("audio_extracted", "fingerprints_audited", "splits_created"))
    assert not (root / "data/manifests").exists()
    assert not list(root.rglob("*.wav"))


def test_analysis_reports_hash_probe_and_pending_counts_without_affecting_artifacts(analysis_case):
    messages = []
    result = workflow.analyze_corpus(*analysis_case, progress=messages.append)
    assert [row["phase"] for row in messages] == ["hash"] * 4 + ["probe"] + ["labels"] * 4
    assert messages[-1] == {"event": "analysis", "phase": "labels", "completed": 4, "total": 4,
                            "title": result["recordings"][-1]["title"], "pending": 0}
    assert "progress" not in result


def test_completed_analysis_reuses_only_fully_verified_inputs_without_writing(analysis_case):
    root, config, output = analysis_case
    first = workflow.analyze_corpus(root, config, output)
    before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in output.iterdir()}
    assert workflow.analyze_corpus(root, config, output) == first
    assert before == {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in output.iterdir()}
    (output / "media.json").write_text("[]")
    with pytest.raises(ValueError, match="evidence changed"):
        workflow.analyze_corpus(root, config, output)


def test_quarantine_invalidates_analysis_on_add_edit_remove_and_during_processing(analysis_case):
    root, config, output = analysis_case
    workflow.analyze_corpus(root, config, output)
    manifest = root / "data/source-manifest.json"
    held = {"video_sha256": json.loads(manifest.read_bytes())["items"][0]["video_sha256"], "reason": "wrong cut"}
    policy = root / "data/quarantine.json"
    save_json(policy, {"schema_version": 1, "items": [held]})
    with pytest.raises(ValueError, match="inputs or evidence changed"):
        workflow.analyze_corpus(root, config, output)
    current = output.with_name("filtered")
    result = workflow.analyze_corpus(root, config, current)
    assert result["quarantined_count"] == 1 and result["quarantined"] == [held]
    assert result["pair_count"] == len(json.loads((current / "media.json").read_bytes())) == 3
    assert result["input_identity"]["quarantine_sha256"] == sha256_file(policy)
    assert held["video_sha256"] not in {pair["video_sha256"] for pair in result["input_identity"]["pairs"]}
    status = workflow.workspace_status(root, config)
    assert (status["registered_pairs"], status["active_pairs"], status["quarantined_count"]) == (4, 3, 1)
    save_json(policy, {"schema_version": 1, "items": [dict(held, reason="different reason")]})
    with pytest.raises(ValueError, match="inputs or evidence changed"):
        workflow.analyze_corpus(root, config, current)
    destination = output.with_name("race")
    with pytest.raises(ValueError, match="Quarantine changed"):
        workflow.analyze_corpus(root, config, destination, progress=lambda _: policy.unlink(missing_ok=True))
    assert not destination.exists()
    with pytest.raises(ValueError, match="inputs or evidence changed"):
        workflow.analyze_corpus(root, config, current)


def test_quarantine_blocks_clip_export_by_path_or_digest_and_excludes_from_bulk(analysis_case, monkeypatch):
    root, config, _ = analysis_case
    item = json.loads((root / "data/source-manifest.json").read_bytes())["items"][0]
    held = {"video_sha256": item["video_sha256"]}
    policy = root / "data/quarantine.json"
    save_json(policy, {"schema_version": 1, "items": [held]})
    dest = root / "artifacts/segments/clean"

    def export(entry, *_):
        assert entry["item"]["video_sha256"] != held["video_sha256"]
        return [{"category": "ordinary"}]

    monkeypatch.setattr(export_segments, "_export_source", export)
    for selector in (item["video_path"], item["video_sha256"]):
        with pytest.raises(ValueError, match="Quarantined"):
            export_segments.export_segments(config, dest, media=selector)
        assert not dest.exists()
    result = export_segments.export_segments(config, dest)
    assert result["count"] == 3 and result["quarantined"] == [held]
    assert result["quarantine_sha256"] == sha256_file(policy)


@pytest.mark.parametrize("fault", ["valid", "pair_count", "linked_report"])
def test_analysis_reuse_cannot_accept_modified_summary_or_linked_report(analysis_case, fault):
    root, config, output = analysis_case
    workflow.analyze_corpus(root, config, output)
    path = output / "analysis.json"
    if fault == "linked_report":
        copy = output.parent / "outside-report.json"
        path.rename(copy)
        path.symlink_to(copy)
    else:
        report = json.loads(path.read_text())
        report[fault] = False if fault == "valid" else 999
        save_json(path, report)
    with pytest.raises(ValueError):
        workflow.analyze_corpus(root, config, output)


@pytest.mark.parametrize("fault", ["orphan", "ass_changed", "unknown_output", "source_overlap", "outside_project"])
def test_analysis_refuses_unregistered_or_changed_sources_and_unsafe_outputs(analysis_case, tmp_path, fault):
    root, config, output = analysis_case
    source = root / "data/source"
    if fault == "orphan":
        (source / "orphan.ass").write_text("unregistered")
    elif fault == "ass_changed":
        path = next(source.rglob("*.ass"))
        path.write_bytes(path.read_bytes() + b"\nmodified")
    elif fault == "unknown_output":
        output.mkdir(parents=True)
        (output / "unrelated").write_text("keep")
    elif fault == "source_overlap":
        output = source
    else:
        output = tmp_path / "elsewhere"
    with pytest.raises(ValueError):
        workflow.analyze_corpus(root, config, output)
    if fault == "unknown_output":
        assert (output / "unrelated").read_text() == "keep"


def test_explicit_recording_domain_is_reflected_in_analysis(analysis_case):
    root, config, output = analysis_case
    manifest = root / "data/source-manifest.json"
    document = json.loads(manifest.read_text())
    for item in document["items"]:
        item["domain"] = "singing"
    save_json(manifest, document)
    report = workflow.analyze_corpus(root, config, output)
    assert report["domain_event_counts"] == {"singing": 8}


def tiny_package(root, status="passed"):
    source = Path(__file__).parent / "ml/fixtures/contract-v1/package"
    target = root / "artifacts/candidate"
    shutil.copytree(source, target)
    manifest = json.loads((target / "manifest.json").read_text())
    manifest.update(modelVersion="workflow-v1", modelId="workflow-v1")
    manifest["training"] = {"trained": True, "qualityAcceptance": {"status": status}}
    save_json(target / "manifest.json", manifest)
    return target


def test_install_and_status_use_an_accepted_trained_package_and_preserve_payload_bytes(tmp_path):
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    config = root / "configs/corpus.json"
    save_json(config, {"source_root": "../data/source", "source_manifest": "../data/source-manifest.json"})
    package = tiny_package(root)
    result = workflow.install_accepted_package(root, package)
    assert result["changed"]
    assert (root / "artifacts/model/model.onnx").read_bytes() == (package / "model.onnx").read_bytes()
    status = workflow.workspace_status(root, config)
    assert status["model"]["acceptance"] == "passed"
    assert status["registered_pairs"] == 0
    assert status["model"]["version"] == "workflow-v1"
    assert not workflow.install_accepted_package(root, package)["changed"]


@pytest.mark.parametrize("trained,status", [(False, "passed"), (True, "not_met")])
def test_install_does_not_infer_acceptance_for_an_unreviewed_candidate(tmp_path, trained, status):
    package = tiny_package(tmp_path, status)
    manifest = json.loads((package / "manifest.json").read_text())
    manifest["training"]["trained"] = trained
    save_json(package / "manifest.json", manifest)
    with pytest.raises(ValueError, match="accepted trained package"):
        workflow.install_accepted_package(tmp_path, package)
    assert not (tmp_path / "artifacts/model").exists()


def encoder_fixture(root):
    prepared = root / "artifacts/prepared/data-v1"
    prepared.mkdir(parents=True)
    save_json(prepared / "corpus.json", {"recordings": []})
    save_json(prepared / "frontend.json", {})
    source = root / "artifacts/context/shared/encoder-package"
    source.mkdir(parents=True)
    (source / "encoder.onnx").write_bytes(b"synthetic fixed encoder")
    (source / "WHISPER-LICENSE.txt").write_text("MIT synthetic fixture")
    import numpy as np
    import torch

    from koumori.ml.whisper_frontend import validate_encoder_frontend

    definition = {"schemaVersion": 1, "algorithm": "whisper-logmel-v1", "sampleRate": 16000,
                  "windowSamples": 400, "fftSize": 400, "hopSamples": 160, "frameCenterOffsetSamples": 0,
                  "inputSamples": 480000, "inputFrames": 3000, "melBins": 80, "hiddenFrames": 1500,
                  "hiddenSize": 768, "encoderStrideSamples": 320, "coreFrames": 1024, "coreHopSamples": 163840,
                  "leftContextSamples": 158080, "rightContextSamples": 158080, "contextStartFrame": 494,
                  "contextFrames": 512, "padding": "zero_pcm_outside_media", "stftPadding": "reflect",
                  "stftCenter": True, "dropLastStftFrame": True, "melLogFloor": 1e-10, "dynamicRange": 8.,
                  "logOffset": 4., "logScale": 4., "hannWindow": torch.hann_window(400).tolist(),
                  "melFilters": np.eye(80, 201, dtype=np.float32).tolist()}
    validate_encoder_frontend(definition)
    save_json(source / "encoder-frontend.json", definition)
    info = {"schemaVersion": 1, "license": "MIT", "qualificationComplete": True, "sourceCheckpointSha256": CHECKPOINT_SHA256,
            "inputName": "mel", "outputName": "hidden", "inputShape": [1, 80, 3000],
            "outputShape": [1, 1500, 768], "dtype": "float32"}
    for filename, key in (("encoder.onnx", "encoderSha256"), ("encoder-frontend.json", "encoderFrontendSha256"),
                          ("WHISPER-LICENSE.txt", "encoderLicenseSha256")):
        info[key] = sha256_file(source / filename)
    save_json(source / "encoder-info.json", info)
    return prepared, source, root / "artifacts/context/data-v1/encoder-package"


def test_new_corpus_reuses_only_the_verified_shared_encoder_without_changing_original(tmp_path):
    prepared, source, output = encoder_fixture(tmp_path)
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    result = workflow.prepare_encoder(tmp_path, prepared, output, source, tmp_path / ".cache/whisper")
    assert result["reused"] and result["shared_source"] == str(source)
    assert before == {path.name: path.read_bytes() for path in output.iterdir()}
    stamps = {path.name: path.stat().st_mtime_ns for path in output.iterdir()}
    assert workflow.prepare_encoder(tmp_path, prepared, output, source, tmp_path / ".cache/whisper")["reused"]
    assert stamps == {path.name: path.stat().st_mtime_ns for path in output.iterdir()}


@pytest.mark.parametrize("fault", ["unqualified", "checksum", "missing_frontend", "not_prepared", "schema", "license"])
def test_context_refuses_unqualified_or_changed_shared_encoder_before_copy(tmp_path, fault):
    prepared, source, output = encoder_fixture(tmp_path)
    if fault == "unqualified":
        info = json.loads((source / "encoder-info.json").read_text())
        info["qualificationComplete"] = False
        save_json(source / "encoder-info.json", info)
    elif fault == "checksum":
        (source / "encoder.onnx").write_bytes(b"changed")
    elif fault == "missing_frontend":
        (source / "encoder-frontend.json").unlink()
    elif fault == "not_prepared":
        (prepared / "corpus.json").unlink()
    else:
        info = json.loads((source / "encoder-info.json").read_text())
        info["schemaVersion" if fault == "schema" else "license"] = 2 if fault == "schema" else "missing"
        save_json(source / "encoder-info.json", info)
    with pytest.raises(ValueError):
        workflow.prepare_encoder(tmp_path, prepared, output, source, tmp_path / ".cache/whisper")
    assert not output.exists()


def test_fresh_checkout_encoder_export_qualifies_against_the_selected_prepared_data(tmp_path, monkeypatch):
    from koumori.ml import speech_encoder

    prepared, source, output = encoder_fixture(tmp_path)
    shared = tmp_path / "missing-shared-encoder"
    calls = []
    monkeypatch.setattr(speech_encoder, "download_checkpoint", lambda cache: calls.append(cache) or Path("checkpoint.pt"))

    def export(checkpoint, destination, *, threads, prepared):
        calls.append((checkpoint, prepared, threads))
        shutil.copytree(source, destination, dirs_exist_ok=True)
        return {"qualificationComplete": True}

    monkeypatch.setattr(speech_encoder, "export_encoder_package", export)
    assert not workflow.prepare_encoder(tmp_path, prepared, output, shared, tmp_path / ".cache/whisper")["reused"]
    assert calls == [tmp_path / ".cache/whisper", (Path("checkpoint.pt"), prepared, 4)]


def test_interrupted_first_encoder_export_is_isolated_and_same_version_can_retry(tmp_path, monkeypatch):
    from koumori.ml import speech_encoder

    prepared, source, output = encoder_fixture(tmp_path)
    monkeypatch.setattr(speech_encoder, "download_checkpoint", lambda cache: Path("checkpoint.pt"))

    def interrupted(checkpoint, destination, **kwargs):
        (destination / "encoder-frontend.json").write_text("partial")
        raise KeyboardInterrupt()

    monkeypatch.setattr(speech_encoder, "export_encoder_package", interrupted)
    with pytest.raises(KeyboardInterrupt):
        workflow.prepare_encoder(tmp_path, prepared, output, tmp_path / "missing", tmp_path / ".cache/whisper")
    assert not output.exists() and not list(output.parent.glob(".encoder-package.encoder-*"))

    def recovered(checkpoint, destination, **kwargs):
        shutil.copytree(source, destination, dirs_exist_ok=True)
        return {"qualificationComplete": True}

    monkeypatch.setattr(speech_encoder, "export_encoder_package", recovered)
    assert not workflow.prepare_encoder(tmp_path, prepared, output, tmp_path / "missing", tmp_path / ".cache/whisper")["reused"]


def test_cli_device_prefers_available_acceleration_without_passing_auto_to_torch(monkeypatch, capsys):
    import torch

    monkeypatch.setattr("sys.argv", ["workflow", "device"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    workflow.main()
    assert capsys.readouterr().out.strip() == "mps"
