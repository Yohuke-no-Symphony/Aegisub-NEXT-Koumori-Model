# Boundary experiments and replay

[简体中文](boundary-experiments.zh-CN.md) · [Back to setup](../README.md)

A lyric can stay on screen after the last note. Use manually checked acoustic labels to measure when the model detects the end of the note. Compare the same predictions with the reviewed ASS to estimate the work needed to produce subtitles. The experiment reports both results separately and leaves the project, acoustic labels and installed package unchanged.

## 1. Select a prepared corpus version

Configure `data/generation.json` as described in [baseline and source group checks](generation-refinement.md). Choose a version with prepared features and context. Run the commands from the repository root and replace `trial-01` with your version. Run the second command only if context features are missing.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs check-baseline --version trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs context --version trial-01
```

Follow [dual timelines and phrase experiments](phrase-review.md) to add manual labels. On training recordings, compare the original interval and the suggestion before confirming what you hear. Use blind review for validation. If only the last note is clear, choose **仅终点** (end only) and leave the onset unknown. Declare acoustic `known_ranges` only for spans where you have listened to and labeled every voice. All other spans remain unknown. Reviewed subtitles can provide weak supervision for splits and joins. Exact vocal boundaries require acoustic labels.

On the desktop training page, select **边界审计** (audit), **边界实验训练** (train) and **边界实验评测** (evaluate) in turn. The CLI runs the same workflow. Training, validation and historical regression use their designated pools. The test set stays closed throughout.

If historical snapping feedback is available, set both the old context directory and the feedback manifest in `data/phrase-feedback.json` as described in [phrase experiment feedback setup](phrase-review.md). Boundary training reads this local configuration directly. Without it, you can still run the comparisons for diagnosis.

### Optional independent AI listening passes

Audit and training read `data/listening/<version>.json` when present. Omit the file to keep the usual workflow. Replace the example version, recording ID and audio SHA-256 with the values from the prepared corpus.

```json
{
  "schema_version": 1,
  "kind": "ai_listening",
  "version": "trial-01",
  "windows": [{
    "split": "train",
    "recording_id": "rec_example",
    "audio_sha256": "<sha256>",
    "origin": 42.0,
    "duration": 6.0,
    "readings": [[[null, 1.02], [2.4, 4.62]], [[null, 1.08], [2.42, 4.58]]],
    "exclude_training": false
  }]
}
```

Run two independent listening passes without access to subtitles or predictions. Give the recording offset (`origin`) and window length (`duration`) in seconds. Each list in `readings` uses seconds relative to the window. Use `null` for an unknown endpoint. An edge must have a unique match in both directions within 100 ms and be at least 150 ms from either window edge. A phrase requires matching both edges of the same interval and a duration of at least 150 ms. Repeated observations from overlapping windows are deduplicated.

- For `train`, set `exclude_training: true` on ambiguous windows such as competing voices. Remaining edges must pass single-voice and manual annotation checks. Training encourages a peak within 50 ms on the agreed side only. It infers no opposite edge, silence or speaker identity. Check `training.listening_start`, `listening_end` and `listening_skipped`.
- `validation` supplies positive-only hit counts in `listening.validation` after selection. Individual validation windows cannot be excluded. Unlabeled regions give no information about false positives. Cross-split source groups, test recordings, changed audio hashes and duplicate windows fail validation.
- This input leaves manual annotations, `known_ranges` and `weak_only` unchanged. The trial archives its own `listening.json`. Replay verifies its digest and recomputes diagnostics independently of the current local file.

Replay returns `listening_tails` per arm. For full phrases with mutually unique onset matches within 250 ms, it classifies the end of that same prediction as early, on time or late. Missing and ambiguous onsets are separate. The `crossed_onset` count identifies late endings that span another agreed onset, excluding 50 ms at either edge of the overhang. This can indicate a missed break or another voice entering. It never forces a split.

## 2. Audit scoring ranges first

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs boundary-audit --version trial-01
```

Hold the predictions fixed and compare two scoring rules. The earlier `contained-v1` protocol counts only predictions entirely inside a reviewed range. The current `reviewed-overlap-v2` protocol handles predictions crossing its boundaries as follows.

- When a prediction links to a reviewed phrase, matching uses its original endpoints. Coverage and excess duration count only the part inside the reviewed range.
- A prediction partly inside the range with no link to a reviewed phrase contributes to `range_uncertain`. The unknown part provides no evidence of a false alarm.
- Predictions wholly outside the reviewed ranges do not count. Unmatched predictions wholly inside still count as extra detections.

Suppose the reviewed range starts at 10.00 s. A reference begins at 10.05 s and a linked prediction begins at 9.80 s. The onset error is 250 ms. The interval from 9.80 to 10.00 s adds no excess duration.

The audit also compares the frozen A0 baseline with B0, which changes only the decoder. Compare them under the same protocol and reference revision. If switching protocols alone changes a score, check the crossing intervals first.

The audit reads only the training and validation pools. Check `usable_start`, `usable_end` and `weak_only` under `training` and `validation` to see which manual endpoints are usable. `partial_training` compares both protocols per partially reviewed recording. On validation, `contained-v1` shows the old A0 scores, while `editorial.A0` and `editorial.B0` show current scores.

## 3. Run all comparisons

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs boundary-train --version trial-01 --device cpu
```

Supported devices are `auto` (default), `cpu`, `mps` and `cuda`. One command runs all comparisons and returns a trial ID. The baseline generation and snapping models stay frozen.

| ID | Configuration | What it tests |
| --- | --- | --- |
| A0 | Frozen October baseline with its original decoder | Common reference |
| A1 | Previous phrase model, seed 17, threshold 0.90 | Existing split and join decisions |
| B0 | Global decoding of baseline predictions, no training | Effect of the decoder alone |
| B1 | Correct offset probabilities only | Weak endings and sustained notes |
| B2 | Correct coverage, onset and offset probabilities | Joint correction of both endpoints |
| B3 | Joint correction with global decoding | Effect of choosing a sequence of phrases, relative to B2 |

B1, B2 and B3 each use seeds 17, 29 and 43. B2 and B3 share the same model for each seed and differ only in decoding. The primary seed is fixed at 17 in advance. Each boundary model fit runs for at most 12 epochs, stops after three consecutive epochs without improvement in monitored loss, and restores the best epoch. Validation comes first, followed by historical projects and snapping feedback. Historical results never influence seed selection.

The report records the experimental B0 and B3 decoder in `decoder_policy`. Moving an edge requires both a model peak and local acoustic evidence. The decoder checks for release and reentry around a pause. It keeps complete phrases separate when the gap exceeds `maxContinuationGapFrames`. Zero disables joining. The original decoder handles the short fragment exception. Only older profiles without this setting use equivalent silent frames to estimate the pause. Alternative intervals are useful for diagnosis only.

## 4. Read the report and retention decision

After training, open `report.json` and `predictions.json` under `artifacts/experiments/<version>-boundaries/<uuid>/`. The report records the experiment settings, comparisons and decision. The second file holds frozen predictions for replay. Keep both files and the original input revisions.

On validation, find A0, A1 and B0 under `controls` and B1, B2 and B3 under `trials[].arms.<ID>.scores`. The `regression` section covers all six configurations on historical projects. `contained-v1.validation` and `contained-v1.regression` preserve A0 summaries under the earlier scoring rules.

| Field | How to read it |
| --- | --- |
| `acoustic_edges` | Onset and offset hits within 50, 100 and 250 ms, matched by voice slot. Includes both individual endpoints and the edges of complete acoustic intervals |
| `acoustic_positive_only` | Number of manually verified whole phrases and matches with both endpoints within 250 ms. Positive examples alone cannot establish a false alarm rate |
| `acoustic` | Coverage, splits, merges, extras and misses within fully reviewed acoustic ranges. This is `null` when there are no such ranges |
| `editorial` | Comparison against reviewed subtitles, overall and for speech and singing. `edits_per_100` estimates edits per 100 reference lines. `extra_seconds` measures excess duration |

A whole-phrase hit requires both endpoints to match the same reference. Each interval can match at most once. `isolated_pairs` includes only unique one-to-one overlaps. Check the sample count alongside the median and P95. The editorial edit estimate counts misses, extras, splits, merges and individual endpoints shifted by more than 100 ms in one-to-one pairs.

Blind labels use voice numbers local to each listening window. The experiment aligns them to frozen A0 before training. A single voice must cover at least half the reviewed phrase with a confidence of at least 0.5. For a single endpoint, only the 250 ms on the voiced side are checked. Overlap, conflicting assignments within a window and insufficient support leave the label unresolved. The original reviews and revisions stay unchanged.

The `blind` section counts reviewed, resolved, remapped and unresolved labels per recording. Both whole-phrase and endpoint hits used for promotion require the reviewed voice. The separate `blind_recall` measure matches times one-to-one across all blind references, including unresolved cases and parent misses, regardless of slot numbers. Unresolved regions cannot supply weak subtitle targets or negative evidence. In `availability`, compare actual hits with the optimistic upper bound across all considered intervals. Mutually exclusive alternatives can contribute to that bound. It plays no role in selection.

Only B1, B2 and B3 can advance. Read the decision in this order.

1. Check `weak_only`. A branch trained with weak supervision alone cannot advance. B1 requires usable manually reviewed offsets.
2. Check `comparison.failures` and `comparison.acoustic_gain` for each seed. The gain vector lists additional whole-phrase hits at 250 ms, then additional onset and offset hits combined at 250, 100 and 50 ms. At least one must increase. All editorial and acoustic safeguards must pass. A tie on editorial F1 is acceptable.
3. All three seeds must pass validation and ONNX parity checks. Compare each configuration’s weakest seed in the order of the gain vector. Exact ties favor the simpler configuration in the order B1, B2, B3.
4. Retaining a validation candidate for the primary seed also requires passing historical regression and snapping feedback checks. Missing required feedback keeps the baseline in place.

Read `status` for the final decision. `selected` records only the configuration chosen on validation. `validation_candidate` retains one ONNX file for the primary seed. `parent_retained` keeps the baseline and removes the trial weights. Review `comparisons` and `feedback` to see why. Historical regression checks previously observed problems. Generalization to fresh material still requires independent evaluation. The experiment never installs or publishes a candidate.

## 5. Replay frozen predictions

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs boundary-evaluate --version trial-01
```

The default is the latest completed trial for that version. To check a specific trial, run the command below instead and replace the example ID with the trial directory name.

Replay also checks the validation decision against the recorded scores, recomputes the historical gates and verifies the final status and the hash of any retained model.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs boundary-evaluate --version trial-01 --trial 0123456789abcdef0123456789abcdef
```

Replay verifies input revisions, the scoring protocol and the SHA-256 digest of the frozen predictions. It then recomputes all six sets of metrics on the version’s registered regression pool (ten projects in the current protocol). An exact match with the report returns `recomputed: true`. This step leaves the report unchanged and runs no training. The trial directory contains `replay.json` only if additional replay inputs were supplied through the Python training API. In that case the command checks that file’s digest too.

If a revision or digest differs, check the version, trial ID, manual annotations and file integrity. For changed inputs, run a new experiment and keep the original report for comparison.

## 6. Train a phrase candidate ranker

Select **候选排序训练** in the desktop trainer or terminal. Run it with the prepared corpus version and pinned baseline. Then select **候选排序评测**. The equivalent commands from the repository root are

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs rank-train --version trial-01 --device cpu
pwsh ./tools.ps1 -Target Cli -ToolArgs rank-evaluate --version trial-01
```

Evaluation defaults to the latest completed ranking trial for that version. To choose another, append `--trial` and its 32-character lowercase hexadecimal directory name. Ranking and boundary experiments have separate trial IDs. Supply the optional listening file from section 1 before training to add acoustic evidence. Without it, reviewed subtitles still support splits and joins.

The ranker compares each edit with keeping the original interval and learns which of several competing edits to prefer. Preferences come only from training recordings. Manual annotations take precedence over listening agreements. Reviewed subtitles can teach segmentation but cannot supply exact vocal endpoints. Actions missing either positive or negative examples receive a score of zero. Inference uses only acoustic changes, voice activity, local boundary peaks and relative durations. It has no access to subtitles, reference times or filenames.

| Arm | Meaning |
| --- | --- |
| A0 | Frozen baseline intervals |
| B0 | Same baseline with the rule-based boundary decoder |
| R1 | Learned ranking of the existing onset, offset, split and join proposals |
| R2 | Same weights as R1 with extra split proposals based on local release and reentry |

Selection protects short replies and overlapping speech. Edits need acoustic support and a score above `log(0.90 / 0.10)` relative to keeping the interval. This score has no speaker or scene-specific calibration. Global selection allows several compatible breaks in a phrase and prevents a simultaneous join and split of the same interval. Proposal counts are diagnostic only.

Open `report.json`, `validation.json` and `predictions.json` under `artifacts/experiments/<version>-ranking/<trial>/`. The first two contain the settings and development predictions for all three seeds. The third contains historical predictions for the fixed primary seed 17. Keep the archived `listening.json` when present.

After historical regression, compare `availability.<recording>.R2.reachability` with R1. The check allows 250 ms on each edge and reports editorial, human acoustic and dual listening references separately. Human acoustic matches also require the same voice slot.

| Diagnosis | Meaning |
| --- | --- |
| `matched` | An output interval matched both edges |
| `not_selected` | A compatible interval passed the acoustic checks but was not selected |
| `acoustic_filter` | Every compatible interval failed an acoustic check |
| `incompatible` | Nearby edges exist but cannot form a single phrase |
| `missing_start`, `missing_end`, `missing_both` | No suitable onset, offset or either edge |

The check includes middle phrases between two breaks and respects minimum duration and join constraints. It considers each reference independently, so several references can share a candidate. Official scores still use one-to-one matching. The diagnosis has no influence on selection.

Replay reports `stability.validation` by comparing complete groups of overlapping intervals within each voice. The `majority` and `unanimous` diagnostics require exact agreement from at least two or all three seeds, respectively. Conflicts keep the original intervals. They never splice endpoints across seeds or influence selection. Promotion requires a measured acoustic improvement, validation safeguards across all seeds, export parity, historical regression and snapping checks. Rejected trials retain only reports and predictions. No trial installs a model.

## 7. Vocal onset and release

Complete a candidate ranking trial first. On the training page, keep its version and device, then run vocal training and evaluation. The detector uses Mel bands and energy changes. Inference requires no subtitle input. The equivalent commands run from the repository root.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs vocal-train --version trial-01 --device cpu
pwsh ./tools.ps1 -Target Cli -ToolArgs vocal-evaluate --version trial-01
```

Both commands accept an optional `--trial`. When omitted, each command takes the latest completed trial from the corresponding directory.

| Action | ID source | Purpose |
| --- | --- | --- |
| Train | `<version>-ranking` | Rebuild the original ranker from its training evidence, verify the ONNX digest and check A0 and R2 predictions |
| Evaluate | `<version>-vocal` | Check source, annotation revisions and predictions, then rescore all seeds and primary historical regression |

Keep the original ranking directory. If a recording gained reviews later, the original ranker can be rebuilt with empty annotations only when the stored revision matches the initial empty digest for that recording. If a previously populated revision has changed or a change to the toolchain or device prevents reproduction, use the saved original environment or run a new ranking trial. Reconstruction leaves local reviews untouched.

Supply manual acoustic reviews or the dual listening file from section 1. The detector uses the current reviews and the local listening file for this version when present and falls back to the ranking snapshot for missing listening data. The ranker always uses its original evidence.

Only explicit endpoints and continuous phrase interiors supervise the detector. A single observed endpoint contributes only to its own side. Continuous interiors teach the detector to ignore accents within a phrase. Unobserved frames remain unknown regardless of subtitle display duration. Training stops with a diagnostic if it lacks either edge evidence or continuous phrases.

Compare the columns of `artifacts/experiments/<version>-vocal/<trial>/report.json`. All variants use the original intervals, activity scores, ranker and ranking threshold.

| Arm | Change |
| --- | --- |
| A0 | Original baseline |
| R2 | Frozen ranking result |
| V1 | Add detected frame peaks for isolated voices |
| V2 | Check those peaks for sustained energy changes across multiple bands |
| V3 | Preserve all R2 proposals and scores. Add breaks only when a release and new onset enclose a sustained drop in band energy |

`reachability` separates editorial, manual acoustic and dual listening diagnostics. Diagnostics and listening scores follow selection. Weak supervision alone cannot promote a model. Promotion requires acoustic improvement over A0 and R2, agreement with export, validation across three seeds, historical regression and snapping checks. No trial installs a model.

## 8. Paired pause training

Finish a vocal experiment from section 7. Select its version on the training page and choose **成对换气训练** or **成对换气评测**. Both commands accept an optional `--trial`. Training takes a vocal trial ID and evaluation takes a pause trial ID. Each defaults to the latest completed trial of the appropriate kind.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs pair-train --version trial-01 --device cpu
pwsh ./tools.ps1 -Target Cli -ToolArgs pair-evaluate --version trial-01
```

Keep the original ranking and vocal experiment directories. Training reconstructs both networks, verifies their ONNX hashes and checks the A0 and R2 intervals. The pause classifier reads the local listening file for this version or falls back to the vocal trial snapshot. Reviewed adjacent phrases must belong to one voice. Dual listening requires both passes to place a release and the next onset consecutively in the same window. Dips inside a continuous phrase provide negative examples. Unlabeled time stays unknown.

The pause classifier uses current reviews and excludes intervals marked as ignored. If both listeners place the same pause inside a reviewed phrase, the disputed area supplies neither pause nor continuity examples. The reviewed endpoints stay intact. The trial remains weakly supervised if manual reviews supply only continuity or only pauses. Windows marked uncertain by either listener or flagged with `exclude_training: true` supply no listening examples to the pause classifier. After changing the review revision, start a new trial to evaluate against the updated labels.

Before training, the optional read-only check below screens training and development windows for shared audio. It returns one-based window numbers and times in seconds. The check whitens 1.5-second probes and flags absolute normalized cross-correlation of at least 0.25. Common backing tracks can trigger a match. Review the audio before drawing conclusions. A clean screen cannot establish independence. No listening records or splits are edited.

```bash
python -m koumori.ml.pair_audit --version trial-01 --listening data/listening/trial-01.json
```

To quarantine a training interval after review, set both `"exclude_training": true` and `"reason": "possible_shared_audio"` on its listening window. The pause classifier then excludes that audio even if another listening window or a later review covers the same time. Setting only `exclude_training` withholds just that listening entry.

Only single-voice intervals that leave at least 500 ms of voice on either side can be split. Two peaks must be 150 to 1000 ms apart with a drop in band energy. The original outer edges stay fixed.

| Arm | Input | Decision |
| --- | --- | --- |
| P1 | A0 | Classifier score above 0.90 |
| P2 | R2 | Classifier score above 0.90 |
| P3 | A0 | Leave one training source out at a time and take the higher of 0.90 and the 99th percentile of continuity scores. Keep A0 if calibration lacks independent sources |

Each row in `candidates.json` contains a zero-based parent index, release and onset in 10 ms frames and a raw logit. The `trials[].calibration.cutoff` field in `report.json` also uses logits. The 0.90 threshold applies after sigmoid and does not estimate accuracy. Evaluation verifies snapshots and candidate records and recomputes development results for all three seeds and historical regression for the primary seed. Weak supervision alone cannot promote a model. Experiments never install weights.

After selection, `reachability` diagnoses editorial, acoustic and dual-listening references separately. Each reference is checked in isolation, so these counts cannot replace one-to-one accuracy metrics.

| Key | Meaning |
| --- | --- |
| `missing_start`, `missing_end`, `missing_both` | The onset, release or both lack candidates within 250 ms |
| `incompatible` | Edges exist but belong to different parents or leave too little voice between pauses |
| `below_cutoff`, `uncalibrated` | A required cut fell below or at the threshold, or independent sources were insufficient for calibration |
| `not_selected`, `split_original` | Another cut won, or an originally matching phrase was split |
| `matched` | An output phrase matches both edges within tolerance |

## 9. Phrase repair

Complete a paired pause trial first. Select repair training or evaluation in the management tool, or run the commands below.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs repair-train --version trial-01 --device cpu
pwsh ./tools.ps1 -Target Cli -ToolArgs repair-evaluate --version trial-01
```

For training, `--trial` identifies the paired pause trial. For evaluation it identifies the repair trial. Omit it to use the latest completed trial of that type. Training defaults to CPU and uses the current listening manifest or the parent snapshot if the manifest is absent. Shared audio exclusions from the parent must remain in force.

The detector learns to distinguish a verified transition from competing peaks inside the same observed phrase or pause. Display times only measure editing cost. All three arms use the same detector, starting from the original A0 intervals.

| Arm | Additional change |
| --- | --- |
| J1 | Join one adjacent pair on the same slot if each side lasts at least 500 ms and the gap is at most 800 ms. Require two weak edges, continuous energy and no competing voice. |
| J2 | Compare release and re-entry options in unchanged original phrases. Both edge scores must exceed 0.90. Abstain when the top two options sharing an edge differ by less than 0.25 in rank score. |
| J3 | Search within 800 ms of a weak original release for sustained acoustic evidence. Protect newly selected internal pauses and overlapping voices. |

Under `artifacts/experiments/<version>-repairs/<trial>/`, the `joins`, `pairs` and `tails` records in `candidates.json` index A0, J1 and J2 inputs respectively. Indices start at zero and positions use 10 ms frames. Evaluation recomputes development results for all three seeds and historical regression for the fixed primary seed. Weak supervision alone cannot promote a candidate. Rejected trials retain only reports, evidence and predictions. The experiment never installs a model.

The evaluation field `changes` counts actual boundary changes across the historical recordings. Each join or split changes two edges. Each release adjustment changes one. Whole-phrase matches, estimated edits, splits and merges are deltas from the preceding step. Editorial scores cover reviewed ranges only, while boundary counts cover entire recordings.

## 10. Release timing

Select release training or evaluation on the training page, or run these commands.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs release-train --version trial-01 --device cpu
pwsh ./tools.ps1 -Target Cli -ToolArgs release-evaluate --version trial-01
```

For training, `--trial` identifies the repair trial. For evaluation it identifies the release trial. Omit it for the latest completed trial of that type. Training defaults to CPU. The repair trial supplies the original A0 control. Training uses the current listening manifest or the parent snapshot if the manifest is absent. Shared audio exclusions remain in force.

A local ranker compares candidate frames within 800 ms of each original end, including the original frame. Inputs include spectra, vocal activity and the original model's boundary scores. Training balances recordings by source and vocal domain. Human release labels have priority. Two unflagged training passes can supply weak evidence only when their endpoints agree one to one within 100 ms. Subtitle end times measure editing cost only. The decoder protects overlaps, replies shorter than 500 ms, competing voices and the next onset.

- E1 requires at least 0.50 probability mass within 100 ms of the candidate, a margin of at least 0.20 over the original position and a sustained spectral change.
- E2 keeps a subset of E1 with at least 0.75 mass and stronger spectral support. It also checks competing peaks and evidence for the original time.

Under `artifacts/experiments/<version>-releases/<trial>/`, `predictions.json` preserves A0, E1 and E2 with identical starts, phrase counts and voice slots. Each row of `candidates.json` contains the zero-based original index, original and revised end frames, local probability mass, spectral change strength and E2 acceptance. Each frame spans 10 ms. Local mass measures concentration and does not estimate accuracy.

Evaluation rechecks development scores for every seed, the primary historical replay and input hashes. In `changes`, earlier and later counts, signed median shift (negative for earlier) and P95 absolute shift cover edited releases across historical recordings. Match and edit deltas compare each arm with A0 in reviewed ranges only. Listening diagnostics cannot qualify a model for promotion. With no human acoustic development evidence, a gain cannot be established. Training never installs a model. Rejected trials retain no weights.

`release_errors` compares each seed with the archived development listening passes. It uses only non-overlapping phrases whose original ends and observed releases are mutually unique within 800 ms. Every arm keeps the same original phrase indices. `excluded` breaks down the remaining points by reason. `new_cuts` counts additional releases more than 100 ms early. Median and P95 measure absolute error in milliseconds. Full listening hit counts continue to cover all observed endpoints.

The additional `release_by_onset` diagnostic anchors complete phrases by their starts. A reference and an A0 phrase must be each other's only start within 250 ms, share time and have no overlap with other phrases on the same side of the comparison. The end error has no cutoff. This exposes merged phrases whose true release is far from the original end. Compare the paired counts and exclusions before comparing the two distributions. Both diagnostics are available for release and dual trials and run after selection.

## 11. Dual timelines

Keep two end times for each phrase. Use the acoustic end to check when the voice stops and the display end to estimate edits against the subtitle layout. Complete a [release timing experiment](#10-release-timing) for the same dataset version first.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs dual-train --version trial-01 --device cpu
pwsh ./tools.ps1 -Target Cli -ToolArgs dual-evaluate --version trial-01
```

For training, `--trial` selects a release trial. For evaluation it selects a dual trial. Omitting it selects the latest completed trial of the corresponding type. Training rechecks the parent and inherits its A0 intervals and listening windows. Training and inference both zero the two distance features relative to the A0 end, retaining acoustic model scores and local spectral changes.

In `artifacts/experiments/<version>-duals/<trial>/`, `predictions.json` stores A0 and both predictions. D1 and D2 share weights and original phrase indices. Each stores the acoustic prediction in `end` and the A0 end in `display_end`, both in seconds. Starts, phrase counts and voice slots stay fixed.

- D1 applies the E1 release rule. Both arms flag `after_display` when the predicted release falls after the display end.
- D2 checks for a competing release more than 200 ms after the proposal and at least 100 ms before the original end. A separate peak with local probability mass of at least 0.15, prominence of at least 0.05 and spectral support of at least 0.15 triggers `competing_release` in both arms. D1 keeps the proposal. D2 retains the original end pending review. Unflagged releases can still clip a voice.
- `candidates.json` lists each changed phrase by its zero-based index with the original, proposed and competing frames and review reason. Each frame spans 10 ms. The record includes proposals withheld by D2.

Evaluation compares `end` with annotated voice boundaries and `display_end` with editorial references and user feedback. The report also measures the cost of substituting releases for display ends in `acoustic_as_display`. Within `changes`, `replace_matches_delta` and `replace_edits_delta` show the resulting changes to matches and estimated edits relative to A0. Preserving display times earns no improvement. Listening diagnostics alone cannot qualify a trial without human acoustic evidence. These experiments leave projects and installed models untouched. Rejected trials retain no weights.

## 12. Internal gaps

Desktop, terminal menus and CLI share these jobs. First complete a [dual timeline trial](#11-dual-timelines) for the same dataset version. For training, `--trial` identifies the dual trial. For evaluation it identifies the internal gap trial. Omitting it selects the latest completed trial of the corresponding type.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs internal-train --version trial-01 --device cpu
pwsh ./tools.ps1 -Target Cli -ToolArgs internal-evaluate --version trial-01
```

Training inherits A0 intervals and listening windows from the parent. Adjacent verified voices supply gaps. Verified continuous phrases supply negative examples. Human labels take precedence. Disputed regions, unresolved reviews and shared-audio exclusions stay out of training. Each seed runs three successive rounds. I1 classifies gaps, I2 adds the strongest false breaks inside continuous voices and I3 ranks alternative locations for both edges. Missing human evidence for either class limits the trial to diagnostics.

Decoding preserves the outer edges and voice slot and skips turns with competing voices. Every 50 ms it tests gaps of 150–1,000 ms, retaining at least 250 ms on either side and between gaps. Only probabilities above 0.90 qualify. Each arm selects compatible gaps inside the same A0 intervals, including positions where A0 predicted no boundary.

Under `artifacts/experiments/<version>-internals/<trial>/`, each entry in `candidates.json` contains a zero-based parent index, two gap boundaries in 10 ms frames and a logit. `predictions.json` holds primary-seed predictions and `validation.json` holds validation predictions for all three seeds. Evaluation recomputes matches, splits, merges and estimated edits, verifying the parent, outer edges and cut traces. Rejected trials retain no weights. These jobs leave installed models and subtitles unchanged.

To test encoder features separately, run `python scripts/probe_internal_context.py --version trial-01` in the training environment. Optionally pass an internal trial ID with `--trial`. I4–I6 repeat the three stages with frozen encoder features. Each training source uses a gap contrast estimated from other sources only, requiring positive evidence from at least two training sources. Validation uses the training pool alone to estimate the contrast. This CPU probe checks export parity and prints JSON diagnostics. Its results cannot select a model.

### 12.1 Short pauses and subtitle breaks

Run the context probe with `--verify-short` to compare pauses, acoustic releases and subtitle breaks. The internal trial must have a verified dual timeline parent and training evidence of continuous voice near pauses.

```shell
python scripts/probe_internal_context.py --version trial-01 --verify-short
```

- I5 supplies the original gaps. I7–I9 check only proposals at the 150 ms minimum. Training uses the same fixed window at the center of observed gaps and within continuous speech. I7 learns to classify gaps. I8 adds the most difficult negatives within continuous voices. I9 compares each gap with nearby continuous speech in the same recording.
- Each entry in `verification.traces` describes a recording. `acoustic.I5` retains every proposal. `short_logits` gives the I7, I8 and I9 logits in the order of the minimum-width proposals. `review_short` preserves the original proposals deferred by I9 for listening. A deferral does not establish that the voice was continuous.
- Combinations such as `D2_I5` use the predicted release only for the last part of the original interval. If the result would be shorter than 250 ms, the original end stays in place. The subtitle timeline keeps its own end times.
- Only verified training layouts supply subtitle break labels. Competing and overlapping voices, shared audio exclusions and ignored regions are skipped. A display break requires at least 500 ms on either side. `display` records conservative choices above 0.90. `suggestions` lists additional compatible choices above 0.70. The `display_*` metrics measure conservative choices alone, while `suggested_*` estimates the cost of accepting all suggestions. These experimental scores are uncalibrated.

This CPU probe retrains three seeds, verifies ONNX decisions and prints diagnostic JSON. It leaves installed models, projects and training labels unchanged.

### 12.2 Verify very short pauses with additional listening windows

Pass `--micro-listening` to run I10–I12 on the same parent trial. The acoustic model, encoder projection, I5 proposals and subtitle break classifier remain fixed. Omit the supplemental file and use `--verify-short` to replay I7–I9.

```shell
python scripts/probe_internal_context.py --version trial-01 --micro-listening train-listening.json
```

Use an `ai_listening` manifest with `schema_version` 1 and the parent's data version. Include only new training windows. Each window supplies `recording_id`, `split` set to `train`, `audio_sha256` for the prepared WAV, `origin` and `duration` in seconds, two independent `readings` and two Boolean uncertainty `flags`. Each pass lists ordered voice intervals in local seconds. A clipped endpoint may be `null`. For a voice spanning the entire window use zero and the duration. Optional `window_sha256` verifies the 16 kHz mono float32 PCM excerpt. Subtitle break votes never train the acoustic verifier.

Windows must be disjoint from one another and from the parent windows. The tool verifies recording identities and audio hashes and screens for correlations with the parent's validation windows. Screen any other evaluation material separately when preparing the manifest. Windows flagged by either listener, excluded regions and suspected shared audio do not supply new observations.

Both passes must identify a common interruption between adjacent voices with overlapping time spans. An observed pause may be shorter than 150 ms. Features still use a 150 ms window. Only the verifier learns from the extra data. The proposal grid and minimum voice duration stay fixed. The probe reports the usable count in `short_training.under_minimum` and rejects a run with none.

I10, I11 and I12 report classification, hard negative mining and comparison with adjacent voice samples. `review_short` records the proposals deferred by I12. The additional `guarded` comparison defers a minimum-width proposal only if all three checkpoints score it below 0.10. These are three checkpoints of one training run. These comparisons do not participate in release selection.

`voice_D2_I5` checks the audio removed by D2 early releases and I5 cuts, independently of I10–I12. A frame classifier learns from the interiors of checked gaps and continuous voices, balancing classes and sources and excluding conflicting labels. Within each existing gap the probe keeps the best supported contiguous pause and can restore voice at either edge. A shortened release can only move back toward its original end. A release previously blocked by a short final fragment stays blocked. This comparison leaves subtitle breaks and display times unchanged.

`voice_training` reports frame and source counts. In each recording under `verification.traces`, each `voice.pause` entry contains a parent index, both original gap endpoints and both revised endpoints. Equal revised endpoints mean the entire gap was restored. Each `voice.release` entry contains the parent index, earlier release, display end and revised release. Indices start at zero and timestamps use 10 ms frames.
