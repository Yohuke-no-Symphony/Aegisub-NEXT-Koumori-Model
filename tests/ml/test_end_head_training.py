import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from koumori.ml import end_head_training as module
from koumori.ml.decoder import make_decoder
from koumori.ml.export import file_hash
from koumori.ml.frontend import save_json


def batch(count=2, *, known=True):
    fused = torch.arange(count * 4 * 64, dtype=torch.float32).reshape(count, 4, 64) / 1000
    target = torch.zeros((count, 3, 64))
    for slot, center in enumerate((20, 35, 50)):
        target[:, slot, center] = 1
    mask = torch.ones_like(target) if known else torch.zeros_like(target)
    capture = torch.zeros_like(target)
    capture[:, :, 10] = 1
    return fused, torch.zeros_like(target), torch.zeros_like(target), target, mask, capture, torch.zeros_like(target)


def options():
    return {"objective": "bce", "localization_weight": 0, "negative_weight": 0, "teacher_weight": 0,
            "capture_weight": 0.2, "capture_threshold": 0.3, "capture_margin": 0.2}


def test_epoch_optimizer_contains_only_two_independent_leaf_tensors_and_preserves_frozen_inputs():
    data = batch()
    before = [value.clone() for value in data]
    weight = torch.nn.Parameter(torch.zeros((3, 4, 1)))
    bias = torch.nn.Parameter(torch.zeros(3))
    optimizer = torch.optim.Adam([weight, bias], lr=0.01)
    frozen = torch.nn.Parameter(torch.tensor([17.0]), requires_grad=False)
    value = module.run_end_epoch([data], weight, bias, "cpu", options(), optimizer)
    assert np.isfinite(value) and value > 0
    assert weight.is_leaf and bias.is_leaf
    assert optimizer.param_groups[0]["params"] == [weight, bias]
    assert set(optimizer.state) == {weight, bias}
    assert torch.count_nonzero(weight) and torch.count_nonzero(bias)
    assert frozen.item() == 17 and frozen.grad is None
    for first, second in zip(before, data, strict=True):
        assert torch.equal(first, second)
        assert not second.requires_grad


def test_validation_epoch_without_optimizer_does_not_mutate_deltas_or_create_gradients():
    weight = torch.nn.Parameter(torch.full((3, 4, 1), 0.1))
    bias = torch.nn.Parameter(torch.full((3,), 0.2))
    first, second = weight.detach().clone(), bias.detach().clone()
    value = module.run_end_epoch([batch()], weight, bias, "cpu", options())
    assert np.isfinite(value)
    assert torch.equal(weight, first) and torch.equal(bias, second)
    assert weight.grad is None and bias.grad is None


def test_unknown_supervision_has_finite_zero_loss_and_zero_gradients_without_changing_parameters():
    weight = torch.nn.Parameter(torch.zeros((3, 4, 1)))
    bias = torch.nn.Parameter(torch.zeros(3))
    optimizer = torch.optim.Adam([weight, bias], lr=0.01)
    value = module.run_end_epoch([batch(known=False)], weight, bias, "cpu", options(), optimizer)
    assert value == 0
    assert torch.all(weight == 0) and torch.all(bias == 0)
    assert torch.all(weight.grad == 0) and torch.all(bias.grad == 0)


def test_nonfinite_inputs_fail_before_any_optimizer_update():
    values = list(batch())
    values[0][0, 0, 0] = np.nan
    weight = torch.nn.Parameter(torch.zeros((3, 4, 1)))
    bias = torch.nn.Parameter(torch.zeros(3))
    optimizer = torch.optim.Adam([weight, bias], lr=0.01)
    with pytest.raises(ValueError):
        module.run_end_epoch([values], weight, bias, "cpu", options(), optimizer)
    assert torch.all(weight == 0) and torch.all(bias == 0)
    assert not optimizer.state


def verification_fixture(monkeypatch, *, nonend_change=False, parity=True, quality=True):
    records = [{"id": "validation", "split": "validation"}, {"id": "reviewed", "split": "train"}]
    original = {record["id"]: np.full((10, 3, 3), 0.25, dtype=np.float32) for record in records}
    candidate = {key: values.copy() for key, values in original.items()}
    for values in candidate.values():
        values[:, :, 2] = 0.4
    if nonend_change:
        values = candidate["validation"]
        values[0, 0, 0] = np.nextafter(values[0, 0, 0], np.float32(1))
    expected = [(record, candidate[record["id"]].copy()) for record in records]
    if not parity:
        candidate["validation"][0, 0, 2] = 0.6
    calls = []
    monkeypatch.setattr(module, "_session", lambda path: path.name)

    def predict(session, record, frontend, slots):
        calls.append((session, record["id"]))
        assert slots == 3
        return (original if session == "parent" else candidate)[record["id"]]

    monkeypatch.setattr(module, "_predict_ort", predict)
    monkeypatch.setattr(module, "compare_candidate_outputs", lambda *args, **kwargs:
                        {"eligible": quality, "failures": [] if quality else [{"gate": "actual_snap"}]})
    monkeypatch.setattr(module, "generation_report", lambda *args: {"generation_report": True})
    return records, expected, calls


def verify(records, expected):
    return module.verify_end_package(Path("parent"), Path("candidate"), records, {}, make_decoder(), make_decoder(),
                                     {"reviewed": True}, expected, 3)


def test_full_dual_ort_verification_requires_exact_nonend_parity_and_complete_quality(monkeypatch):
    records, expected, calls = verification_fixture(monkeypatch)
    report, comparison, proof = verify(records, expected)
    assert report == {"generation_report": True} and comparison["eligible"]
    assert proof["passed"] and proof["coverage_start_bitwise_unchanged"] and proof["probability_parity"]
    assert proof["full_validation_recordings"] == proof["reviewed_training_recordings"] == 1
    assert not proof["test_features_read"] and not proof["independent_quality_acceptance"]
    assert calls == [("parent", "validation"), ("candidate", "validation"), ("parent", "reviewed"), ("candidate", "reviewed")]


def test_one_ulp_of_actual_ort_nonend_drift_cannot_pass_even_with_probability_parity_and_better_quality(monkeypatch):
    records, expected, _ = verification_fixture(monkeypatch, nonend_change=True)
    _, comparison, proof = verify(records, expected)
    assert comparison["eligible"] and proof["probability_parity"]
    assert not proof["coverage_start_bitwise_unchanged"] and not proof["passed"]


def test_failed_probability_parity_cannot_pass_with_exact_nonend_and_better_quality(monkeypatch):
    records, expected, _ = verification_fixture(monkeypatch, parity=False)
    _, comparison, proof = verify(records, expected)
    assert comparison["eligible"] and proof["coverage_start_bitwise_unchanged"]
    assert not proof["probability_parity"] and not proof["passed"]
    assert proof["maximum_probability_errors"]["validation"] > 0.19


def test_failed_actual_quality_cannot_pass_with_exact_nonend_and_probability_parity(monkeypatch):
    records, expected, _ = verification_fixture(monkeypatch, quality=False)
    _, comparison, proof = verify(records, expected)
    assert proof["coverage_start_bitwise_unchanged"] and proof["probability_parity"]
    assert not comparison["eligible"] and not proof["passed"]


def test_test_recordings_are_rejected_before_either_ort_package_is_loaded(monkeypatch):
    monkeypatch.setattr(module, "_session", lambda *args: pytest.fail("must not open an ORT session for test features"))
    with pytest.raises(ValueError, match="test features"):
        verify([{"id": "test", "split": "test"}], [])


def baseline_summary(score=0.5):
    return {"segment_f1_50ms": score, "mean_iou": 0.8,
            **{edge + "_" + metric: 0.5 for edge in ("start", "end") for metric in ("precision", "recall", "f1")}}


def trainer_fixture(tmp_path, monkeypatch, *, eligible=False):
    paths = {key: tmp_path / key for key in ("cache", "prepared", "context", "capacity", "parent", "output")}
    for key in ("cache", "prepared", "context", "capacity", "parent"):
        paths[key].mkdir(parents=True)
    save_json(paths["cache"] / "corpus.json", {"synthetic_cache": True})
    save_json(paths["context"] / "corpus.json", {"synthetic_context": True})
    cache = {"slots": 3, "context_width": 4, "prepared_corpus_sha256": "a" * 64, "frontend_sha256": "b" * 64,
             "parent_initialization": {"packageDirectory": str(paths["parent"]), "manifestSha256": "c" * 64,
                                       "decoder": make_decoder()},
             "context_identity": {"context_corpus_sha256": file_hash(paths["context"] / "corpus.json")},
             "recordings": [{"id": "train", "split": "train"}, {"id": "validation", "split": "validation"}]}
    parent = torch.nn.Linear(4, 3).eval().requires_grad_(False)
    capacity_configuration = {"cache_corpus_sha256": file_hash(paths["cache"] / "corpus.json"),
                              "parent_manifest_sha256": cache["parent_initialization"]["manifestSha256"],
                              "windows": [{"recording_id": "train", "begin_frame": 0}]}
    save_json(paths["capacity"] / "configuration.json", capacity_configuration)
    save_json(paths["capacity"] / "capacity-summary.json", {
        "passed": True, "configuration_sha256": file_hash(paths["capacity"] / "configuration.json")})
    datasets = {}
    for split, count in (("train", 2), ("validation", 1)):
        value = TensorDataset(*batch(count))
        value.recordings = [record for record in cache["recordings"] if record["split"] == split]
        value.weights = [1.0] * count
        value.domains = ["speech", "singing"] if split == "train" else ["speech"]
        value.supervision_identity = {"synthetic_split": split}
        datasets[split] = value
    monkeypatch.setattr(module, "load_frozen_parent", lambda *args: (cache, parent, {}))
    monkeypatch.setattr(module, "FrozenEndDataset", lambda cache, frontend, split, decoder, output: datasets[split])
    monkeypatch.setattr(module, "replay_sampling", lambda dataset, *args: (list(dataset.weights), {"synthetic_replay": True}))
    monkeypatch.setattr(module, "load_feedback_spec", lambda *args: ({"reviewed": True}, {"recording_ids": ["train"]}))
    monkeypatch.setattr(module, "source_hash", lambda: "synthetic-source")
    monkeypatch.setattr(module, "predict_cached_end", lambda record, *args, **kwargs: np.full((10, 3, 3), .25, np.float32))
    monkeypatch.setattr(module, "generation_report", lambda *args: {"summary": baseline_summary()})
    monkeypatch.setattr(module, "refinement_summary", lambda report: report["summary"])
    monkeypatch.setattr(module, "select_end_head_candidate", lambda baseline, actual, decoder, **kwargs:
                        (copy.deepcopy(decoder), {"summary": baseline_summary(.6)}, {"selected_eligible": True}) if eligible
                        else (None, None, {"selected_eligible": False}))
    folds = []

    def fold(model, delta_weight, delta_bias):
        folds.append((delta_weight.detach().clone(), delta_bias.detach().clone()))
        return copy.deepcopy(model), {"passed": True, "non_end_weights_unchanged": True}

    monkeypatch.setattr(module, "fold_end_delta", fold)
    return paths, parent, folds


def train(paths, **kwargs):
    return module.train_end_head(paths["cache"], paths["prepared"], paths["context"], paths["output"],
                                  version="synthetic-head", feedback_manifest=paths["capacity"] / "feedback.json",
                                  capability_report=paths["capacity"] / "capacity-summary.json",
                                  epochs=4, patience=2, batch_size=1, objective="bce", teacher_weight=0,
                                  capture_weight=0, **kwargs)


def test_no_eligible_epoch_preserves_parent_and_never_exports_after_complete_epoch_sampling(tmp_path, monkeypatch):
    paths, parent, folds = trainer_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "export_end_head_package", lambda *args, **kwargs: pytest.fail("rejected epochs cannot export"))
    run = module.run_end_epoch
    samples = []

    def checked(loader, weight, bias, device, options, optimizer=None):
        if optimizer is not None:
            samples.append(loader.sampler.num_samples)
            assert sum(len(group["params"]) for group in optimizer.param_groups) == 2
        return run(loader, weight, bias, device, options, optimizer)

    monkeypatch.setattr(module, "run_end_epoch", checked)
    result = train(paths)
    assert result["status"] == "parent_retained" and result["selected_epoch"] == 0
    assert not result["frozen_test_read"] and not result["independent_quality_acceptance"]
    assert samples == [2, 2]
    assert len(list((paths["output"] / "epochs").glob("*.pt"))) == 2
    assert any(torch.count_nonzero(weight) for weight, _ in folds[:-1])
    delta = torch.load(paths["output"] / "selected-delta.pt", weights_only=True)
    assert torch.count_nonzero(delta["delta_weight"]) == torch.count_nonzero(delta["delta_bias"]) == 0
    saved = torch.load(paths["output"] / "best.pt", weights_only=True)
    assert all(torch.equal(saved[key], value) for key, value in parent.state_dict().items())
    assert not (paths["output"] / "package").exists()


def test_completed_parent_retained_training_reuses_verified_artifacts_without_new_epochs(tmp_path, monkeypatch):
    paths, _, _ = trainer_fixture(tmp_path, monkeypatch)
    first = train(paths)
    before = {str(path): (file_hash(path), path.stat().st_mtime_ns) for path in paths["output"].rglob("*") if path.is_file()}
    monkeypatch.setattr(module, "run_end_epoch", lambda *args, **kwargs: pytest.fail("completed training must not rerun"))
    assert train(paths) == first
    assert {str(path): (file_hash(path), path.stat().st_mtime_ns) for path in paths["output"].rglob("*") if path.is_file()} == before


def test_resume_restores_leaf_optimizer_and_rng_to_match_uninterrupted_training(tmp_path, monkeypatch):
    paths, _, _ = trainer_fixture(tmp_path / "uninterrupted", monkeypatch)
    train(paths)
    reference = torch.load(paths["output"] / "last.pt", weights_only=True)
    resumed, _, _ = trainer_fixture(tmp_path / "interrupted", monkeypatch)
    emit = module.emit

    def interrupt(path, event):
        emit(path, event)
        if event["epoch"] == 1:
            raise RuntimeError("synthetic interruption after durable checkpoint")

    monkeypatch.setattr(module, "emit", interrupt)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        train(resumed)
    monkeypatch.setattr(module, "emit", emit)
    assert train(resumed)["status"] == "parent_retained"
    restored = torch.load(resumed["output"] / "last.pt", weights_only=True)
    for key in ("delta_weight", "delta_bias", "torch_rng"):
        assert torch.equal(restored[key], reference[key])
    assert restored["epoch"] == reference["epoch"] == 2
    assert restored["stale"] == reference["stale"] == 2
    for index in reference["optimizer"]["state"]:
        for key, expected in reference["optimizer"]["state"][index].items():
            assert torch.equal(restored["optimizer"]["state"][index][key], expected)


def test_export_failure_quarantines_partial_package_and_falls_back_to_parent(tmp_path, monkeypatch):
    paths, parent, _ = trainer_fixture(tmp_path, monkeypatch, eligible=True)
    monkeypatch.setattr(module, "canonical_examples", lambda *args: [(np.zeros((82, 2048), np.float32),
                                                                     np.zeros((768, 512), np.float32))])
    monkeypatch.setattr(module, "verify_fold_examples", lambda *args: {"passed": True})

    def failed_export(parent, candidate, output, **kwargs):
        output.mkdir()
        (output / "partial.onnx").write_bytes(b"synthetic unfinished candidate")
        raise ValueError("synthetic export parity failure")

    monkeypatch.setattr(module, "export_end_head_package", failed_export)
    monkeypatch.setattr(module, "verify_end_package", lambda *args: pytest.fail("failed export must not be verified"))
    result = train(paths)
    assert result["status"] == "parent_retained" and result["selected_epoch"] == 0
    assert not result["rejected_candidate"]["proof"]["passed"]
    assert (paths["output"] / "rejected-package-ort/partial.onnx").is_file()
    assert not (paths["output"] / "package").exists()
    saved = torch.load(paths["output"] / "best.pt", weights_only=True)
    assert all(torch.equal(saved[key], value) for key, value in parent.state_dict().items())


def test_capacity_report_from_another_parent_cannot_authorize_full_training(tmp_path, monkeypatch):
    paths, _, _ = trainer_fixture(tmp_path, monkeypatch)
    path = paths["capacity"] / "configuration.json"
    configuration = json.loads(path.read_text())
    configuration["parent_manifest_sha256"] = "d" * 64
    save_json(path, configuration)
    save_json(paths["capacity"] / "capacity-summary.json", {"passed": True, "configuration_sha256": file_hash(path)})
    monkeypatch.setattr(module, "run_end_epoch", lambda *args, **kwargs: pytest.fail("capacity identity must be checked first"))
    with pytest.raises(ValueError, match="Capacity report"):
        train(paths)
