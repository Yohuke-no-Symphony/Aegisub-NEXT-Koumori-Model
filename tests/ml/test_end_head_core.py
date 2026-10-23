"""End-only training helpers never alter the frozen coverage/start model."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from test_end_head_cache import setup_inputs

from koumori.ml import end_head_core as module
from koumori.ml.contextual_model import ContextualTimingModel
from koumori.ml.end_head_cache import prepare_end_head_cache
from koumori.ml.frontend import save_json


@pytest.fixture
def prepared_cache(tmp_path):
    inputs = setup_inputs(tmp_path)
    cache = prepare_end_head_cache(*inputs[:4])
    return inputs, cache


def test_load_recovers_exact_immutable_parent_and_validates_all_hashes_without_rewriting(prepared_cache):
    inputs, expected = prepared_cache
    paths = [path for path in inputs[3].rglob("*") if path.is_file()]
    before = {str(path): (path.stat().st_ino, path.stat().st_mtime_ns, module.file_hash(path)) for path in paths}
    cache, model, frontend = module.load_frozen_parent(inputs[3], inputs[0])
    assert cache == expected
    assert frontend == inputs[5]
    assert not model.training
    assert not any(layer.training for layer in model.modules())
    assert not any(parameter.requires_grad for parameter in model.parameters())
    for key, value in inputs[6].state_dict().items():
        assert torch.equal(value, model.state_dict()[key])
    assert before == {str(path): (path.stat().st_ino, path.stat().st_mtime_ns, module.file_hash(path)) for path in paths}


@pytest.mark.parametrize("fault", ["held_out", "incomplete", "corpus_hash", "parent_state", "configuration", "metadata", "payload"])
def test_loader_rejects_incomplete_held_out_or_tampered_cache(prepared_cache, fault):
    inputs, cache = prepared_cache
    root = inputs[3]
    if fault in ("held_out", "incomplete", "corpus_hash"):
        if fault == "held_out":
            cache["recordings"][0]["split"] = "test"
        elif fault == "incomplete":
            cache["complete"] = False
        else:
            cache["prepared_corpus_sha256"] = "0" * 64
        save_json(root / "corpus.json", cache)
    elif fault == "parent_state":
        path = Path(cache["parent_state_path"])
        path.write_bytes(path.read_bytes() + b"tampered")
    elif fault == "configuration":
        configuration = json.loads((root / "configuration.json").read_text())
        configuration["device"] = "other"
        save_json(root / "configuration.json", configuration)
    elif fault == "metadata":
        path = Path(cache["recordings"][0]["end_cache_metadata_path"])
        metadata = json.loads(path.read_text())
        metadata["configuration_sha256"] = "0" * 64
        save_json(path, metadata)
    else:
        path = Path(cache["recordings"][0]["end_cache_fused_path"])
        path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError):
        module.load_frozen_parent(root, inputs[0])


def test_zero_delta_reproduces_parent_probabilities_exactly_and_trims_last_core(prepared_cache):
    _, cache = prepared_cache
    record = cache["recordings"][0]
    output = module.predict_cached_end(record, torch.zeros(3, 4, 1), torch.zeros(3), batch_size=1)
    logits = np.load(record["end_cache_parent_path"], allow_pickle=False)
    expected = torch.from_numpy(logits.copy()).sigmoid().permute(0, 3, 1, 2).reshape(-1, 3, 3).numpy()
    assert output.shape == (record["frame_count"], 3, 3)
    np.testing.assert_array_equal(output, expected[:record["frame_count"]])


def test_nonzero_delta_changes_only_end_probabilities(prepared_cache):
    _, cache = prepared_cache
    record = cache["recordings"][0]
    zero = module.predict_cached_end(record, torch.zeros(3, 4, 1), torch.zeros(3))
    changed = module.predict_cached_end(record, torch.full((3, 4, 1), 0.2), torch.full((3,), 0.3))
    np.testing.assert_array_equal(zero[:, :, :2], changed[:, :, :2])
    assert not np.array_equal(zero[:, :, 2], changed[:, :, 2])
    assert np.isfinite(changed).all()


def test_fold_changes_only_end_rows_and_keeps_parent_storage_independent():
    torch.manual_seed(17)
    parent = ContextualTimingModel(slots=3, width=2, context_width=4).eval().requires_grad_(False)
    with torch.no_grad():
        parent.correction.weight.normal_(std=0.2)
        parent.correction.bias.normal_(std=0.1)
    before = {key: value.clone() for key, value in parent.state_dict().items()}
    delta_weight, delta_bias = torch.full((3, 4, 1), 0.01), torch.tensor([0.1, -0.2, 0.3])
    candidate, proof = module.fold_end_delta(parent, delta_weight, delta_bias)
    assert proof["passed"] is True
    assert proof["end_rows"] == [2, 5, 8]
    assert proof["delta_parameter_count"] == 15
    for key, value in parent.state_dict().items():
        assert torch.equal(value, before[key])
        assert candidate.state_dict()[key].data_ptr() != value.data_ptr()
        if key not in ("correction.weight", "correction.bias"):
            assert torch.equal(candidate.state_dict()[key], value)
        else:
            assert torch.equal(candidate.state_dict()[key][[0, 1, 3, 4, 6, 7]], value[[0, 1, 3, 4, 6, 7]])
    assert torch.equal(candidate.correction.weight[[2, 5, 8]], before["correction.weight"][[2, 5, 8]] + delta_weight)
    assert torch.equal(candidate.correction.bias[[2, 5, 8]], before["correction.bias"][[2, 5, 8]] + delta_bias)


def test_production_width_has_exactly_195_delta_parameters():
    parent = ContextualTimingModel(slots=3, width=64, context_width=64)
    _, proof = module.fold_end_delta(parent, torch.zeros(3, 64, 1), torch.zeros(3))
    assert proof["delta_parameter_count"] == 195
    assert proof["changed_end_rows"] == []


@pytest.mark.parametrize("fault", ["weight_shape", "bias_shape", "double", "nan", "infinity"])
def test_invalid_deltas_are_rejected_without_parent_mutation(fault):
    parent = ContextualTimingModel(slots=3, width=2, context_width=4)
    before = {key: value.clone() for key, value in parent.state_dict().items()}
    weight, bias = torch.zeros(3, 4, 1), torch.zeros(3)
    if fault == "weight_shape":
        weight = torch.zeros(3, 5, 1)
    elif fault == "bias_shape":
        bias = torch.zeros(2)
    elif fault == "double":
        weight = weight.double()
    elif fault == "nan":
        weight[0, 0, 0] = float("nan")
    else:
        bias[0] = float("inf")
    with pytest.raises(ValueError):
        module.fold_end_delta(parent, weight, bias)
    assert all(torch.equal(value, before[key]) for key, value in parent.state_dict().items())


def test_predict_rejects_held_out_before_opening_any_file(monkeypatch):
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("Held-out features must not be opened."))
    with pytest.raises(ValueError, match="test"):
        module.predict_cached_end({"split": "test"}, torch.zeros(3, 4, 1), torch.zeros(3))


def test_predict_rejects_tampered_payload_and_delta_shape(prepared_cache):
    _, cache = prepared_cache
    record = cache["recordings"][0]
    with pytest.raises(ValueError, match="metadata"):
        module.predict_cached_end(record, torch.zeros(3, 5, 1), torch.zeros(3))
    path = Path(record["end_cache_parent_path"])
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        module.predict_cached_end(record, torch.zeros(3, 4, 1), torch.zeros(3))


def test_full_forward_verification_proves_exact_non_end_outputs_and_reports_end_changes():
    torch.manual_seed(29)
    parent = ContextualTimingModel(slots=3, width=2, context_width=4).eval()
    with torch.no_grad():
        parent.correction.weight.normal_(std=0.1)
    candidate, _ = module.fold_end_delta(parent, torch.full((3, 4, 1), 0.1), torch.ones(3) * 0.2)
    rng = np.random.default_rng(43)
    examples = [(rng.normal(size=(82, 2048)).astype(np.float32), rng.normal(size=(768, 512)).astype(np.float32))]
    proof = module.verify_fold_examples(parent, candidate, examples)
    assert proof["passed"] is True
    assert proof["coverage_start_exact"] is True
    assert proof["mixed_probability_proxy_used"] is False
    assert proof["onnx_or_csharp_deployment_verified"] is False
    assert proof["examples"][0]["maximum_end_probability_change"] > 0
    assert proof["examples"][0]["maximum_end_logit_change"] > 0


def test_zero_delta_full_forward_is_unchanged_and_non_end_weight_mutations_are_rejected():
    parent = ContextualTimingModel(slots=3, width=2, context_width=4).eval()
    candidate, _ = module.fold_end_delta(parent, torch.zeros(3, 4, 1), torch.zeros(3))
    examples = [(np.zeros((82, 2048), np.float32), np.zeros((768, 512), np.float32))]
    proof = module.verify_fold_examples(parent, candidate, examples)
    assert proof["examples"][0]["maximum_end_probability_change"] == 0
    with torch.no_grad():
        candidate.correction.bias[1] += 0.1
    with pytest.raises(ValueError, match="non-end weights"):
        module.verify_fold_examples(parent, candidate, examples)


@pytest.mark.parametrize("fault", ["empty", "shape", "dtype", "nan"])
def test_full_forward_examples_require_explicit_finite_fp32_contract(fault):
    parent = ContextualTimingModel(slots=3, width=2, context_width=4).eval()
    candidate, _ = module.fold_end_delta(parent, torch.zeros(3, 4, 1), torch.zeros(3))
    features, context = np.zeros((82, 2048), np.float32), np.zeros((768, 512), np.float32)
    examples = [(features, context)]
    if fault == "empty":
        examples = []
    elif fault == "shape":
        examples = [(features[:, :-1], context)]
    elif fault == "dtype":
        examples = [(features.astype(np.float64), context)]
    else:
        context[0, 0] = np.nan
    with pytest.raises(ValueError):
        module.verify_fold_examples(parent, candidate, examples)
