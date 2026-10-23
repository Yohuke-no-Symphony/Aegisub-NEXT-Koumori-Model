"""Public dual-head builder provenance and completion proofs cannot be bypassed on reuse."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from onnxruntime.capi.onnxruntime_pybind11_state import RuntimeException
from test_end_head_export import real_parent

from koumori.ml import generation_snap_build as module
from koumori.ml.candidate_comparison import generation_snap_report
from koumori.ml.end_head_cache import prepare_end_head_cache
from koumori.ml.end_head_core import fold_end_delta
from koumori.ml.feedback import load_feedback_spec
from koumori.ml.frontend import save_json
from koumori.ml.generation_snap_validation import _package_snapshot
from koumori.ml.selection import refinement_summary

__all__ = ['real_parent']


def seal_source(case):
    configuration = json.loads((case.source / 'configuration.json').read_text())
    result = {
        'status': 'parent_retained', 'model_version': 'source-test',
        'configuration_sha256': module.file_hash(case.source / 'configuration.json'),
        'source_code_sha256': configuration['source_code_sha256'],
        'completion_artifacts': {str(path.relative_to(case.source)): module.file_hash(path)
            for path in case.source.rglob('*') if path.is_file() and path.name != 'end-head-summary.json'},
    }
    save_json(case.source / 'end-head-summary.json', result)


def reseal_build(case):
    path = case.output / 'generation-snap-summary.json'
    result = json.loads(path.read_text())
    if (case.output / 'package/manifest.json').is_file():
        result['manifest_sha256'] = module.file_hash(case.output / 'package/manifest.json')
    result['completion_artifacts'] = {str(p.relative_to(case.output)): module.file_hash(p)
        for p in case.output.rglob('*') if p.is_file() and p.name not in ('console.log', 'generation-snap-summary.json')}
    save_json(path, result)


@pytest.fixture
def build_case(tmp_path, monkeypatch, real_parent):
    parent, model, _, _ = real_parent
    prepared, context = parent.parent / 'prepared', parent.parent / 'context'
    cache_root = tmp_path / 'cache'
    cache = prepare_end_head_cache(prepared, context, parent, cache_root)
    request = {'recording_id': 'train', 'segment_id': 'train-sentence'}
    feedback_path = tmp_path / 'feedback.json'
    save_json(feedback_path, {'schema_version': 1, 'purpose': 'reviewed_training_feedback',
        'corpus_sha256': cache['prepared_corpus_sha256'], 'segments': [request],
        'acceptance': {'whole_sentence_segments': [request], 'snap_segments': [request], 'distinct_sentence_pairs': []}})
    _, feedback_identity = load_feedback_spec(feedback_path, cache, cache['prepared_corpus_sha256'])
    source = tmp_path / 'source'
    snapshot = source / 'source-snapshot'
    snapshot.mkdir(parents=True)
    for path in Path(module.__file__).parent.glob('*.py'):
        shutil.copyfile(path, snapshot / path.name)
    configuration = {'purpose': 'validation_only_frozen_terminal_output_training', 'model_version': 'source-test',
        **{name: cache[name] for name in ('parent_initialization', 'prepared_corpus_sha256', 'frontend_sha256', 'context_identity')},
        'source_code_sha256': module._snapshot_hash(snapshot), 'cache_corpus_sha256': module.file_hash(cache_root / 'corpus.json'),
        'feedback': feedback_identity, 'frozen_test_read': False}
    save_json(source / 'configuration.json', configuration)
    weight, bias = torch.full((3, 4, 1), .01), torch.tensor([.1, -.2, .3])
    folded, proof = fold_end_delta(model, weight, bias)
    checkpoint = source / 'epochs/epoch-1.pt'
    checkpoint.parent.mkdir()
    torch.save({'configuration_sha256': module.file_hash(source / 'configuration.json'), 'epoch': 1,
                'delta_weight': weight, 'delta_bias': bias, 'model': folded.state_dict(), 'non_end_invariance': proof}, checkpoint)
    torch.save({'configuration_sha256': module.file_hash(source / 'configuration.json'), 'epoch': 1}, source / 'last.pt')
    torch.save(model.state_dict(), source / 'best.pt')
    torch.save({'delta_weight': torch.zeros_like(weight), 'delta_bias': torch.zeros_like(bias)}, source / 'selected-delta.pt')
    save_json(source / 'selected-decoder.json', cache['parent_initialization']['decoder'])
    save_json(source / 'parent-validation.json', {'fixture': 'source-parent'})
    save_json(source / 'selected-validation.json', {'fixture': 'source-parent'})
    case = SimpleNamespace(parent=parent, prepared=prepared, context=context, cache_root=cache_root,
        cache=cache, source=source, checkpoint=checkpoint, output=tmp_path / 'build', feedback=feedback_path,
        calls=[], verification_exception=None, verification_fault=None)
    seal_source(case)

    # Numerical export stays real. The final verifier is a controlled unit boundary;
    # its actual three-session behavior is tested separately in test_generation_snap_validation.
    def verify(parent_package, package, records, frontend, spec, expected_generation, expected_snap):
        case.calls.append('verify')
        if case.verification_exception is not None:
            raise case.verification_exception
        assert [record['split'] for record in records] == ['validation', 'train']
        for (_, old), (_, new) in zip(expected_generation, expected_snap, strict=True):
            np.testing.assert_array_equal(old[..., :2], new[..., :2])
        decoder = json.loads((package / 'decoder.json').read_text())
        report = generation_snap_report(expected_generation[:1], expected_snap[:1], decoder)
        measured = refinement_summary(report)
        comparison = {'eligible': case.verification_fault != 'quality', 'candidate': measured,
            'gates': {key: case.verification_fault != 'quality' for key in
                      ('raw_refinement', 'micro', 'actual_snap', 'per_recording', 'feedback', 'strict_rank')},
            'failures': [] if case.verification_fault != 'quality' else [{'gate': 'actual_snap'}]}
        proof = {'passed': case.verification_fault is None, 'provider': 'CPUExecutionProvider',
            'generation_probabilities_bitwise_unchanged': case.verification_fault != 'generation',
            'snap_coverage_start_bitwise_unchanged': case.verification_fault != 'nonend',
            'probability_parity': case.verification_fault != 'parity',
            'maximum_probability_errors': {record['id']: {'generation': 0., 'snap': 0.} for record in records},
            'absolute_tolerance': 1e-5, 'relative_tolerance': 1e-4,
            'full_validation_recordings': 1, 'reviewed_training_recordings': 1,
            'parent_package_sha256': _package_snapshot(parent_package, False)[1],
            'candidate_package_sha256': _package_snapshot(package, True)[1],
            'candidate_manifest_phase': 'before_adding_verification_metadata',
            'routing': {'generation': 'model.onnx', 'snap': 'snap-model.onnx', 'shared_encoder': 'encoder.onnx'},
            'independent_quality_acceptance': False, 'test_features_read': False}
        return report, comparison, proof

    monkeypatch.setattr(module, 'verify_generation_snap_package', verify)
    return case


def build(case):
    return module.build_generation_snap(case.cache_root, case.prepared, case.checkpoint, case.output,
        version='build-test', feedback_manifest=case.feedback, snap_end_threshold=.25)


def test_public_builder_exports_the_exact_source_and_binds_the_final_manifest_proof(build_case):
    case = build_case
    before = {p.name: p.read_bytes() for p in case.parent.iterdir()}
    result = build(case)
    assert result['status'] == 'validation_improved' and result['ort_verified']
    assert result['selected_epoch'] == 1 and result['trainable_parameters'] == 15
    assert not result['published'] and not result['test_features_read'] and not result['independent_quality_acceptance']
    manifest = json.loads((case.output / 'package/manifest.json').read_text())
    configuration = json.loads((case.output / 'configuration.json').read_text())
    assert manifest['schemaVersion'] == 3 and manifest['modelVersion'] == 'build-test'
    assert manifest['training']['configuration'] == configuration
    assert manifest['training']['sourceCheckpoint'] == {'path': str(case.checkpoint), 'sha256': module.file_hash(case.checkpoint)}
    assert manifest['generationSnapExport']['fullValidationVerified']
    assert manifest['training']['qualityAcceptance']['status'] == 'not_met'
    assert manifest['training']['cpuOrtValidation']['comparison_sha256'] == module.file_hash(case.output / 'selected-ort-comparison.json')
    assert manifest['training']['cpuOrtValidation']['validation_sha256'] == module.file_hash(case.output / 'selected-ort-validation.json')
    assert result['manifest_sha256'] == module.file_hash(case.output / 'package/manifest.json')
    assert (case.output / 'package/model.onnx').read_bytes() == before['model.onnx']
    assert before == {p.name: p.read_bytes() for p in case.parent.iterdir()}
    assert case.calls == ['verify']


def test_completed_public_build_reuses_exact_bytes_without_export_or_verification(build_case, monkeypatch):
    case = build_case
    first = build(case)
    before = {str(p): (module.file_hash(p), p.stat().st_mtime_ns, p.stat().st_ino)
              for p in case.output.rglob('*') if p.is_file()}
    monkeypatch.setattr(module, 'export_generation_snap_package', lambda *a, **k: pytest.fail('must reuse completed export'))
    monkeypatch.setattr(module, 'verify_generation_snap_package', lambda *a, **k: pytest.fail('must reuse complete proof'))
    assert build(case) == first
    assert before == {str(p): (module.file_hash(p), p.stat().st_mtime_ns, p.stat().st_ino)
                      for p in case.output.rglob('*') if p.is_file()}


@pytest.mark.parametrize('fault', ['generation', 'nonend', 'parity', 'quality'])
def test_any_hard_gate_or_quality_failure_is_quarantined_and_remains_rejected_on_reuse(build_case, fault):
    case = build_case
    case.verification_fault = fault
    result = build(case)
    assert result['status'] == 'candidate_rejected' and not result['ort_verified'] and result['package'] is None
    assert not (case.output / 'package').exists()
    assert (case.output / 'rejected-package').is_dir()
    assert build(case) == result
    assert case.calls == ['verify']
    if fault != 'quality':
        assert json.loads((case.output / 'selected-ort-comparison.json').read_text())['eligible']


@pytest.mark.parametrize('field', ['selected', 'selected_epoch', 'model_version'])
def test_summary_metrics_epoch_or_version_cannot_be_forged_while_artifact_hashes_still_match(build_case, field):
    case = build_case
    build(case)
    path = case.output / 'generation-snap-summary.json'
    result = json.loads(path.read_text())
    if field == 'selected':
        result[field]['mean_iou'] += .1
    else:
        result[field] = 999 if field == 'selected_epoch' else 'different-version'
    save_json(path, result)
    with pytest.raises(ValueError):
        build(case)


def test_rejected_summary_cannot_be_relabelled_as_an_upgrade(build_case):
    case = build_case
    case.verification_fault = 'parity'
    build(case)
    path = case.output / 'generation-snap-summary.json'
    result = json.loads(path.read_text())
    result.update(status='validation_improved', ort_verified=True, package=str(case.output / 'rejected-package'))
    save_json(path, result)
    with pytest.raises(ValueError):
        build(case)


def test_rehashed_snap_payload_and_manifest_cannot_reuse_stale_probability_proof(build_case):
    case = build_case
    build(case)
    package = case.output / 'package'
    (package / 'snap-model.onnx').write_bytes((package / 'model.onnx').read_bytes())
    path = package / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['snapModelSha256'] = module.file_hash(package / 'snap-model.onnx')
    save_json(path, manifest)
    reseal_build(case)
    with pytest.raises(ValueError):
        build(case)


@pytest.mark.parametrize('fault', ['configuration', 'checkpoint', 'comparison_hash', 'validation_hash', 'source_snapshot'])
def test_rehashed_package_metadata_still_requires_original_training_and_report_links(build_case, fault):
    case = build_case
    build(case)
    path = case.output / 'package/manifest.json'
    manifest = json.loads(path.read_text())
    if fault == 'configuration':
        manifest['training']['configuration']['snap_end_threshold'] = .4
    elif fault == 'checkpoint':
        manifest['training']['sourceCheckpoint']['sha256'] = '0' * 64
    elif fault.endswith('_hash'):
        manifest['training']['cpuOrtValidation'][fault.replace('_hash', '_sha256')] = '0' * 64
    else:
        snapshot = next((case.output / 'source-snapshot').glob('*.py'))
        snapshot.write_text(snapshot.read_text() + '\n')
    save_json(path, manifest)
    reseal_build(case)
    with pytest.raises(ValueError):
        build(case)


@pytest.mark.parametrize('fault', ['checkpoint_configuration', 'future_epoch', 'noncanonical', 'nonend_model', 'zero_delta', 'source_snapshot'])
def test_public_builder_rejects_a_resealed_but_invalid_source_checkpoint_before_export(build_case, monkeypatch, fault):
    case = build_case
    state = torch.load(case.checkpoint, map_location='cpu', weights_only=True)
    if fault == 'checkpoint_configuration':
        state['configuration_sha256'] = '0' * 64
    elif fault == 'future_epoch':
        state['epoch'] = 2
        case.checkpoint = case.source / 'epochs/epoch-2.pt'
    elif fault == 'noncanonical':
        case.checkpoint = case.source / 'copies/epoch-1.pt'
        case.checkpoint.parent.mkdir()
    elif fault == 'nonend_model':
        state['model']['local.output.bias'][0] += 1
    elif fault == 'zero_delta':
        state['delta_weight'].zero_()
        state['delta_bias'].zero_()
        state['model'] = torch.load(case.source / 'best.pt', map_location='cpu', weights_only=True)
    else:
        snapshot = next((case.source / 'source-snapshot').glob('*.py'))
        snapshot.write_text(snapshot.read_text() + '\n')
    torch.save(state, case.checkpoint)
    seal_source(case)
    monkeypatch.setattr(module, 'export_generation_snap_package', lambda *a, **k: pytest.fail('source must fail first'))
    with pytest.raises(ValueError):
        build(case)
    assert not case.output.exists()


@pytest.mark.parametrize('error', [ValueError('synthetic parity failure'), RuntimeError('synthetic runtime failure'),
                                  RuntimeException('synthetic native verification failure')])
def test_verifier_exceptions_cannot_leave_a_visible_package_and_have_a_durable_rejection(build_case, error):
    case = build_case
    case.verification_exception = error
    result = build(case)
    assert result['status'] == 'candidate_rejected' and not result['ort_verified']
    assert result['package'] is None and not (case.output / 'package').exists()
    assert (case.output / 'rejected-package').is_dir()
    assert not json.loads((case.output / 'ort-verification.json').read_text())['passed']
    assert build(case) == result
