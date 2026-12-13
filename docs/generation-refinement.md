# Incremental generation training and project regression

[简体中文](generation-refinement.zh-CN.md)

This experiment updates the context and fusion layers that generate subtitle intervals. It keeps the deployed encoder, local acoustic weights, frontend, decoder and snapping model fixed. All commands write to separate experiment directories. Installation and publishing remain manual.

## Reproduce the controlled experiment

Activate the project Python environment at the repository root. The following example uses the local layout from December 13, 2026. Media, caches and weights are external to Git. The examples use POSIX shell line continuations. PowerShell users can put each command on a single line. Use `--device cpu` without Metal. Select new output paths for repeat runs. An identical audit can be reused.

```sh
# from the repository root in the project Python environment
python -m koumori.ml audit-splits \
  --previous artifacts/prepared/2026.10.23.1 --prepared artifacts/prepared/2026.12.12.1 \
  --exclude rec_ec1481562ed964e2 --exclude rec_e3d20ec6d7b9718d \
  --exclude rec_b233e1dc2568ba8f --exclude rec_3d7d96f5429ad2cb \
  --exclude rec_3b8a1b48e84c4a20 --exclude rec_435d036032621a6e \
  --output artifacts/experiments/generation-20261213/split-audit.json

python scripts/compare_generation_baselines.py \
  --previous artifacts/prepared/2026.10.23.1 --prepared artifacts/prepared/2026.12.12.1 \
  --context-root artifacts/context/2026.12.12.1 \
  --audit artifacts/experiments/generation-20261213/split-audit.json \
  --package artifacts/model --package artifacts/runs/2026.12.12.1/package \
  --package artifacts/runs/2026.12.12.1-context/package \
  --output artifacts/experiments/generation-20261213/baselines.json

python -m koumori.ml refine-generation \
  --previous artifacts/prepared/2026.10.23.1 --prepared artifacts/prepared/2026.12.12.1 \
  --context-root artifacts/context/2026.12.12.1 \
  --audit artifacts/experiments/generation-20261213/split-audit.json \
  --acoustic artifacts/models/2026.10.24.1 --parent artifacts/models/2026.10.25.1 \
  --deployed artifacts/model --device mps --epoch-samples 2048 --epochs 12 \
  --output artifacts/runs/2026.12.13.2-generation

python -m koumori.ml build-generation-candidate \
  --run artifacts/runs/2026.12.13.2-generation --previous-context artifacts/context/whisper-small-v1 \
  --feedback-manifest artifacts/feedback/sentence-context-20261024.json \
  --version 2026.12.13.2 --output artifacts/experiments/generation-20261213/verification-paired
```

- The audit links both inventories by media and audio hashes and verified source groups. The new inventory must cover all earlier media. Verify overlapping excerpts and re-encodes with the audio fingerprint pipeline first. Repeat `--exclude` with recording IDs or full media hashes to protect entire project sources. Update the exclusions for your own projects.
- The control uses common training sources. The extended arm replaces speech draws with additional dialogue while preserving sampled music, mixed and unknown windows. Sources that switched historical partitions stay out of training and development. Historical regression scores include all current validation recordings, with previous training exposure identified separately. Project labels are for scoring after prediction freeze.
- Restore the schema 1 acoustic ancestor and schema 2 generation graph against their original corpus. Compare them to the deployed schema 3 graph before fitting. Only normalization statistics may differ in the new raw feature contract. Apply the deployed statistics. Supervision covers checked regions and the exact closing edge. Model selection never uses test features.
- B1 continues training on common sources. B2 adds speech. C1 uses the sparse boundary loss. C2 also anchors trusted parent predictions. B2, C1 and C2 share their draw sequence. Retain overlap weighting, discount repeated sources by the square root of the source window count, and allocate a 10% mixture to hard examples within strata. Each epoch uses 2,048 draws, batch size 8 and learning rate 0.00005. Each arm starts with a 100-step overfit probe. Stop after six consecutive epochs without an eligible gain.
- Replicate only the eligible seed 17 winner at seeds 29 and 43. All three must pass. Guard macro segment F1 and mean IoU overall and separately for speech and singing. The maximum allowed per-recording IoU drop is 0.03. Also check pooled counts, actual snapping and reviewed examples.
- After selection, verify every historical validation recording and reviewed legacy example with CPU ONNX against PyTorch. The absolute and relative tolerances are 1e-5 and 1e-4. Legacy feedback sharing a current test source is allowed only for explicitly excluded engineering regressions. The report records these intersections and the verifier uses the legacy feedback cache. Failure retains the parent. Only a passing run leaves a `package/` directory, with independent quality acceptance still set to `not_met`.

## Freeze predictions before scoring

```sh
python -m koumori.ml compare-generation \
  --package artifacts/model --package artifacts/runs/2026.12.12.1-context/package \
  --audio clip.f32 --reference editorial.json --audio clip.f32 --reference acoustic.json \
  --output artifacts/experiments/clip-comparison
```

Supply mono 16 kHz float32 WAV or little-endian `.f32`. Pair each `--audio` with one `--reference` in order. References are JSON arrays in seconds on the same origin, for example `[{"start":0.58,"end":2.1}]`. The first package is the baseline. Predictions, probabilities and hashes for every package are frozen before scoring reads the labels. Multiple references for the same PCM are reported separately.

Open the HTML report to inspect boundary shifts, splits, merges and missed intervals. Both boundaries of the same prediction must fall within ±250 ms for a one-to-one hit. The 50 ms interval F1 also accounts for extra predictions. Review background speech separately when the editorial track omits it. The offline D1 experiment tests anchored gaps of 200–600 ms, supported weak tails and internal breaks while protecting concurrent voices and distinct short utterances.

## December 13, 2026 results

All 1,026 new events from 25 recordings were dialogue. Isolating six project sources left 45 common and 65 extended training recordings, a net addition of 841 speech intervals. Only one validation source contains singing. Each arm stopped after six epochs and all four fell short of the deployed baseline.

| Package | Development F1 at 50 ms, 5 recordings | Historical F1 at 50 ms, 9 recordings |
|---|---:|---:|
| Deployed 2026.10.25.14 | 31.65% | 35.64% |
| December 12 acoustic candidate | 24.21% | 25.95% |
| December 12 contextual candidate | 27.66% | 33.01% |
| C2 epoch 1, diagnostic only | 30.67% | 34.80% |

D1 did not improve development F1 for the deployed model. Keep the existing package and default decoding. Future data collection should include independent singers, sustained accompaniment, breaths and overlapping voices. Reserve unseen speech, singing and mixed sources before training.
