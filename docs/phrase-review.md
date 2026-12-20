# Dual timelines and phrase experiments

[简体中文](phrase-review.zh-CN.md) · [Back to setup](../README.md)

A lyric may stay on screen for half a second after the last note. Keep the subtitle timing and mark the audible end in **困难样本** (difficult examples). Both timelines use the same audio, so you can measure subtitle layout and vocal boundaries separately.

| Data | Purpose |
| --- | --- |
| Editorial timeline (`editorial`) | Keeps the reviewed ASS display times and line breaks |
| Acoustic timeline (`acoustic`) | Marks audible intervals by ear, even if only a few phrases have been checked |
| Individual endpoints (`edges`) | Marks a verified onset or offset and leaves the other side unknown |
| Boundaries (`boundaries`) | Records whether to split, join or preserve overlapping voices at a particular time and slot |

The experiment trains a small phrase model on the accepted model’s output. It adapts the boundary decision to speech and singing. The generation and snapping models, original ASS and installed package stay unchanged.

## 1. Select an existing prepared version

Follow the [README](../README.md) to install the tools, register reviewed examples, analyze the corpus and prepare features. Configure `data/generation.json` as described in [baseline and split audit](generation-refinement.md). Run the examples from the repository root and replace `trial-01` with your prepared version. Check the baseline first. Run the second command only if this version lacks context features.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs check-baseline --version trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs context --version trial-01
```

Analysis and training verify the baseline package, split, corpus and encoder. If they disagree, check the quarantine list, source groups and version, then prepare the affected data and context again. Listening requires `ffplay` on your `PATH`.

## 2. Listen and review one case

Run `pwsh ./tools.ps1` and open **困难样本**.

1. Choose the prepared version. If **先提取上下文** (extract context first) appears, select it and wait until it finishes. Then select **分析困难样本** (analyze). If a queue already exists, select **读取列表** (load list). The detector searches the training split for missed or extra intervals, shifted edges, possible splits and merges, weak vocals and overlapping voices.
2. Combine search terms with spaces. Use `singing boundary` for singing cases near an adjustable boundary or `speech interval` to check entire spoken phrases. You can also search by project, issue or ID. Select a case and use **含前后 1 秒** for a second of context on each side. Then check the onset and tail with **试听区间** (play selection). Both play the prepared source WAV. Context does not change the saved interval.
3. Adjust the start, end, boundary and slot. Use seconds from the beginning of the full recording with a decimal point. The zero-based `slot` identifies a model channel. For split, join or overlap, the boundary must lie within the selection, including its endpoints.
4. Save one decision. The queue refreshes after each save. Clear **只看待复核** (pending only) to revisit a case. A new decision for that case replaces its previous one.

Start with `representative singing`. The queue rotates between source groups, sampling weak tails, late endings, possible merged or split phrases, shifted or missing onsets, and controls that closely match the editorial timing. The first batch includes up to 72 singing examples plus 24 speech, short reply and overlap checks. Other categories fill the gaps when one category is scarce. Recordings from the same source share a quota.

Inspect the waveform and spectrogram. Use A/B playback to compare the original range and the suggested interval. Suggestions alone never create training labels. The original range is in `original_start` and `original_end`. Suggested positions are in `suggested_start` and `suggested_end`. The `evidence` field identifies the basis for each hint. Check the voice slot and both times by ear.

| Control | CLI value | When to use it |
| --- | --- | --- |
| 确认声学区间 | `acoustic` | You can hear both edges of one complete phrase. Confirm just that interval. |
| 仅起点 | `start` | Confirm only the start field. End and boundary times are for navigation. |
| 仅终点 | `end` | Confirm only the end field. Start and boundary times are for navigation. |
| 切分 | `split` | Two distinct phrases meet at this boundary. |
| 续接 | `join` | Both sides belong to one phrase, such as a small gap in a sustained note. |
| 重叠 | `overlap` | Voices overlap. Exclude this point from single-voice split and join training. |
| 忽略 | `ignore` | The evidence is inconclusive. Resolve the case without adding an interval or a boundary label. |

The queue’s `kind` describes a suspected issue. The reviewer supplies the `decision`. For example, `kind=split` flags a possible false split. Choose `join` if you hear a continuous note. Leave the case pending if you want to listen again.

Choosing `end` on a case previously marked `start` replaces its previous decision. Choose `acoustic` once both sides are known. Each source group’s `annotation_count` includes manual intervals, endpoints and boundary decisions. The `usable_edges` count gives two endpoints to each complete phrase and one to each individual endpoint. Split, join, overlap and ignore add no endpoints. Training still checks the voice slot, timing distance and conflicting labels.

For the terminal interface, run `pwsh ./tools.ps1 -Target Cli`. Select **新任务** (new job), then **困难样本分析** (analyze). When it finishes, open **复核** (review) and select the same version. **确认区间** confirms an acoustic interval. **显示全部** shows resolved cases too.

### Review from the command line

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-analyze --version trial-01
$queue = pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-list --version trial-01 | ConvertFrom-Json
$queue.cases | Where-Object representative | Sort-Object representative_rank |
    Select-Object id, project, domain, action, kind, selection_reason, start, end, time, slot, decision
```

Choose a case by ID. Inspect its `predicted` intervals and listen. Time fields reflect the last saved values on previously reviewed cases. Remove the filter and sorting stages to view the entire queue.

```powershell
$id = Read-Host 'Case ID'
$case = $queue.cases | Where-Object id -eq $id
if (!$case) { throw 'Unknown case' }
$case | ConvertTo-Json -Depth 4
ffplay -nodisp -autoexit -ss $case.start -t ($case.end - $case.start) -i $case.audio_path
```

Run this example only after confirming the two parts belong together. To adjust the selection, edit `$case.start`, `$case.end`, `$case.time` and `$case.slot` as needed, then listen again.

```powershell
$queue = pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-review --version trial-01 `
  --case-id $case.id --revision $case.revision --decision join `
  --start $case.start --end $case.end --time $case.time --slot $case.slot | ConvertFrom-Json
```

The `revision` covers the entire recording. Select the next case from the returned `$queue`. If your revision is stale, run `phrase-list` again and check the changes. If the baseline or corpus changed, rerun `phrase-analyze`. The queue lives in `artifacts/experiments/<version>-phrases/cases.json`. Human labels live separately in `data/annotations/<media_sha256>/annotations.json`. If the recording, audio stream, split or editorial timing no longer matches, verify the sources before reusing labels from another version.

New queues use `evaluation_protocol` value `reviewed-overlap-v2`. Older queues remain readable as `contained-v1`. Reanalyze to regenerate the candidates. Reviewed cases absent from the new predictions remain available under **历史复核** (review history). Cases marked `range_uncertain` cross a reviewed range without enough evidence to classify a false alarm. They are excluded from representative sampling.

### Independent blind labelling

Choose **独立盲标** (blind review) and select training or validation recordings. Windows start at media zero and last 10 seconds, except for a possible shorter final window. This mode shows the source audio and your own blind labels. It hides ASS times, model output, suggestions, assisted reviews and their counts. Blind review works before analysis. Validation requires independent listening, and test recordings are excluded.

In blind review, voice numbers apply only within the current window. Give the same voice the same number. Training and evaluation align those numbers with the frozen baseline while preserving your timestamps. Mark simultaneous voices as **重叠** (overlap). Ambiguous assignments remain unresolved.

Use `--blind` for both listing and saving. First list the validation windows.

```powershell
$blind = pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-list --version trial-01 --blind | ConvertFrom-Json
$blind.cases | Where-Object split -eq validation | Select-Object id, project, start, end, decision
```

The following command plays a window before prompting for **absolute seconds from media zero** and a voice slot. If you cannot verify a whole phrase, cancel or change the decision to `--decision start` or `--decision end`. Supply a valid playback range even when checking one endpoint.

```powershell
$id = Read-Host 'Blind case ID'
$window = $blind.cases | Where-Object id -eq $id
if (!$window) { throw 'Unknown window' }
ffplay -nodisp -autoexit -ss $window.start -t ($window.end - $window.start) -i $window.audio_path
$start = Read-Host 'Verified start in media seconds'
$end = Read-Host 'Verified end in media seconds'
$slot = Read-Host 'Voice slot'
$blind = pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-review --version trial-01 --blind `
  --case-id $window.id --revision $window.revision --decision acoustic `
  --start $start --end $end --time $window.time --slot $slot | ConvertFrom-Json
```

After you confirm a phrase, the same window provides another blank entry for the next phrase. Choose `ignore` on the blank entry once finished. Earlier labels stay in place. Blind review accepts individual endpoints, complete phrases, overlaps and ignored cases. Completing the window never labels unmarked portions as silence.

## 3. Optional batch import of human labels

Confirming a phrase provides positive evidence only for that slot. Add an interval to acoustic `known_ranges` only after checking **all voices** throughout it. Unmarked portions inside that interval can be treated as silence. Use an empty list `[]` if no range has been fully checked. Full ASS review alone gives no acoustic coverage.

An acoustic label can supervise just one side of an internal boundary. Checking the first phrase can teach the model where its tail ends while leaving the next onset and the join decision unknown. Position adjustments require a supported internal boundary and are limited to 100 ms per side. With no acoustic labels for a side, its initial offset stays at zero. Editorial timing supplies only segmentation evidence.

This sample `data/acoustic-labels.json` assumes you checked every voice from 10 to 14 seconds. Replace it with actual labels. Intervals in a slot cannot overlap. Put simultaneous voices in separate slots. Optional `domain` values are `speech`, `singing`, `mixed` and `unknown`.

```json
{
  "known_ranges": [{"start": 10.0, "end": 14.0}],
  "acoustic": [
    {"start": 10.24, "end": 11.87, "slot": 0, "domain": "speech"},
    {"start": 12.06, "end": 13.42, "slot": 0, "domain": "speech"}
  ],
  "boundaries": [{"time": 11.96, "slot": 0, "decision": "split"}],
  "edges": [{"time": 15.21, "slot": 0, "edge": "end"}]
}
```

Run this Python example from the repository root using the project’s `.venv`. It imports independently prepared human labels into an unlabelled validation recording. Validation labels are for evaluation only. For training recordings, select from `inputs.train`. Test recordings are excluded.

```python
import json
from pathlib import Path
from koumori.data.annotations import load_annotations, save_annotations
from koumori.ml.phrase_inputs import load_inputs

root = Path.cwd()
inputs = load_inputs(root, "trial-01")
record_id = input("Validation recording ID: ").strip()
record = next(r for r in inputs.dev if r["id"] == record_id)
labels = json.loads((root / "data/acoustic-labels.json").read_text(encoding="utf-8"))
current = load_annotations(root, record)
if any(current[key] for key in ("acoustic", "known_ranges", "boundaries", "edges", "reviews")):
    raise ValueError("Existing labels require manual comparison")
updated = save_annotations(root, record, revision=current["revision"], **labels)
print(updated["revision"])
```

`save_annotations` atomically replaces the whole batch and retains individual review decisions. The example verifies only the offset in slot 0 at 15.21 seconds. Coverage and onset near it stay unknown. Omit `edges` to preserve previous batch endpoints or pass `[]` to clear them. To revise a batch, compare the original batch against the current revision. The loaded view includes case decisions, so writing it back as a batch would duplicate those labels.

## 4. Train with three seeds

Select **短句实验训练** (phrase experiment) or run the command below. It reads the prepared corpus, context features and current labels. Verified boundaries and acoustic labels for the matching voice slot can provide supervision independently. Where this evidence is absent, only candidates fully contained in a reviewed region may use editorial segmentation. Overlap, unknown regions and conflicting labels cannot supply ordinary negative examples. Queue size can differ from the actual number of training examples.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-train --version trial-01 --device auto
```

If historical feedback is available, configure the local `data/phrase-feedback.json` before training. Replace the example paths with the historical context directory and its corresponding feedback manifest. Both paths are relative to the repository root.

```json
{
  "schema_version": 1,
  "previous_context": "artifacts/context/history-v1",
  "feedback_manifest": "artifacts/feedback/review-v1.json"
}
```

For a one-off override, supply both arguments together. Use this command in place of the previous training command.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-train --version trial-01 --device cpu `
  --previous-context artifacts/context/history-v1 `
  --feedback-manifest artifacts/feedback/review-v1.json
```

Without historical feedback, training and evaluation still run and only the report is kept. Providing just one argument or invalid files raises an error.

## 5. Interpret the report

Each completed run writes `artifacts/experiments/<version>-phrases/<trial>/report.json`. A successful job means the experiment finished. Check `status` for the outcome.

- `parent_retained` keeps the baseline and removes this experiment’s weights. Inspect `trials[].comparison.failures`, `regression.comparison` and `feedback` for the reason. Missing historical feedback appears as `null`.
- `validation_candidate` means all three seeds passed validation and the first, preselected seed passed historical regression and feedback checks. Only that seed’s `phrase.onnx` remains next to the report. The experiment never installs or publishes a model.

Check the editorial, acoustic and manual boundary counts in `evidence`. Compare `baseline` against `trials[].scores` overall and for speech and singing. Inspect F1, interval intersection over union, coverage, splits, merges, misses and extra predictions. F1 is averaged across recordings at separate tolerances of 50, 100 and 250 ms. Both edges of a prediction must match the same reference within tolerance, with each interval matched at most once. Validation requires a strict improvement in overall editorial F1 at 50 ms along with the other safeguards.

Complete `acoustic` metrics cover only fully reviewed acoustic ranges. This field is `null` if no range can be scored. The separate `acoustic_positive_only` entry counts all marked acoustic references and hits within 250 ms. These counts cannot establish a false-positive rate.

`proposal_diagnostics` estimates an upper bound on matches with both edges within 250 ms. It fixes the original predicted boundaries, considers a single split or join without manual position corrections, and allows mutually exclusive alternatives into the same matching pool. This optimistic bound helps identify references with no suitable proposal. It provides no training input and may exceed the number of matches achievable in a single output.

**Historical checks and previously examined validation sets only measure known cases.** Three seeds test repeatability. The report still sets `independent_test_verified` to `false`. For an independent estimate on new material, reserve entire source groups that have never been used for training, selection or tuning.
