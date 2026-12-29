<p align="center">
  <img src="docs/assets/koumori-icon.png" width="112" alt="AegiNext Koumori icon" />
</p>

<h1 align="center">AegiNext Koumori</h1>

<p align="center">Audio-based subtitle timing and smart snapping for AegiNext</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#1-setup">Setup</a> ·
  <a href="#3-analyze-and-train">Train a model</a> ·
  <a href="#5-preview-accept-and-install-in-aeginext">Use in AegiNext</a>
</p>

Koumori trains AegiNext's automatic timing and smart snapping models on manually reviewed ASS subtitles and matching audio files or video soundtracks. It learns how the original subtitles were timed, including cue breaks, gaps, and overlaps. Its output consists of subtitle time intervals.

The current accepted model is **2026.10.25.14**. It is installed in `artifacts/model/`, with the previous version in `artifacts/model.previous/`. The model supports Windows x64 and macOS on Apple Silicon.

For **Speaker recognition**, see the [model bundle and setup guide](#speaker-recognition). The timing model alone supports automatic timing and snapping. Speaker recognition also uses Nemotron 3, CAM++ and SOND + SV.

## 1. Setup

Install **PowerShell 7.2+**, **uv**, and **FFmpeg**. Make sure `pwsh`, `uv`, `ffmpeg`, and `ffprobe` are available in your terminal. The commands are the same on Windows and macOS.

```powershell
# Install the pinned Python 3.12, training dependencies, and Whisper encoder dependencies.
pwsh ./scripts/koumori.ps1 Setup

# Show the data directory, registered sample count, and installed model.
pwsh ./scripts/koumori.ps1 Status
```

The project uses `.venv/`, `.tools/`, and `.cache/` for the Python environment, downloads, cached packages, and temporary files. The corpus and training output live in `data/` and `artifacts/`. The first Whisper encoder setup downloads pretrained weights. Later runs reuse the local copy.

Script parameters resolve relative paths from the **repository root**, regardless of the directory from which you launch the script. Source paths in `configs/corpus.json` resolve from the directory containing that file.

## 2. Add reviewed samples

You can stage a media file (MP4, MKV, MOV, M4V, M4A, MP3, WAV or FLAC) and its matching reviewed ASS file in `data/incoming/`. Register the pair so the import tool can copy the files, standardize their names, compute hashes, and update the manifest.

### Import with the Codex skill

Codex discovers the repository's [sample import skill](.agents/skills/aeginext-koumori-import/SKILL.md) from `.agents/skills/aeginext-koumori-import/`. Describe the files and the ranges you reviewed.

```text
$aeginext-koumori-import Import data/incoming/sample.mp4 and its matching ASS.
The title is “Sample”, the content is speech, and I reviewed the entire clip.
```

The skill runs `AddSample`. Start training separately. If you reviewed only part of the clip, provide the reviewed ranges or a JSON file. To revise a registered ASS file, explicitly request a replacement.

Anyone with the full repository, including `.agents/skills/`, can use the skill. If the skill list has yet to refresh, restart Codex. Install it under `~/.agents/skills/` only if you need it across multiple projects.

### Desktop, terminal and command line

Install the **.NET 10 SDK**. From the repository root, the four commands below build both apps, start the Avalonia desktop, open the Terminal.Gui dashboard, and print CLI help, respectively.

```powershell
pwsh ./tools.ps1 Build -Target All
pwsh ./tools.ps1
pwsh ./tools.ps1 Run -Target Cli
pwsh ./tools.ps1 Run -Target Cli -ToolArgs --help
```

Desktop and Cli share Core in the [tools solution](tools/AegiNext.Koumori.Tools.sln). Both call the project's PowerShell and Python workflows. Opening either client reads the existing corpus, results and job history. Training and model installation are separate operations.

1. **Import.** Select the media and reviewed ASS. The picker can find a unique same-stem companion. Declare full coverage or supply a ranges JSON file. Rendered footage, audio files and specific audio streams are supported. The stream index is the absolute `ffprobe` stream index. A new recording uses its first audio stream by default. Override stale ASS references only after checking that the selected media matches the subtitle timeline. The override keeps the original cue times.
2. **Mapping.** Scan the ASS, inspect examples and counts by style, actor and effect, and edit role, language, domain and usage. Unmapped entries start as pending. Choose a usage, add rules to the draft and save locally. Save As exports a portable JSON profile. Both clients show matches and translations that still need pairing.
3. **Analysis.** Choose a fresh version. Follow file checks, media inspection, cue analysis and pending counts in the job log. Filter by title, subtitle path or review status, inspect individual findings and load a recording for revision. Explicitly enable updates and declare coverage again. Use a new version after a revision.
4. **Preparation and training.** Prepare features for the reviewed report. Select the prepared version, device and hyperparameters. Projects with a pinned baseline open on incremental training. Acoustic training, context extraction, context training and the full pipeline are also available. The results distinguish selection metrics, baseline measurements and acceptance status.
5. **Phrase review.** Open **困难样本** to listen to training examples, mark audible intervals and decide where to split or join. [Dual timelines and phrase experiments](docs/phrase-review.md) covers the review queue, optional acoustic labels and training with three seeds. This experiment never installs a model.
6. **Boundary experiments and candidate ranking.** Compare onset and offset timing against manual acoustic labels, then check how much editing the project timeline needs. [Boundary experiments and replay](docs/boundary-experiments.md) covers the scoring audit, candidate ranking, agreement across three seeds and replay of saved predictions.
7. **Vocal onset and release.** Freeze an existing ranker and train a detector from observed voice edges and sustained phrases. Compare candidate availability, whole-phrase matches and false splits with the [vocal training guide](docs/boundary-experiments.md#7-vocal-onset-and-release).
8. **Paired pauses.** Freeze a vocal trial and train a classifier to distinguish pauses from sustained singing or speech. Compare extra and missed cuts in the [paired pause guide](docs/boundary-experiments.md#8-paired-pause-training).
9. **Phrase repair.** Use `repair-train` and `repair-evaluate` to check false cuts, competing onsets and release timing separately. See [phrase repair](docs/boundary-experiments.md#9-phrase-repair).
10. **Release timing.** Keep phrase starts, counts and voice slots fixed while comparing acoustic releases with subtitle end times. See [release timing](docs/boundary-experiments.md#10-release-timing).
11. **Dual timelines.** Use `dual-train` and `dual-evaluate` to check clipped voices and the cost of substituting acoustic releases for subtitle ends. See [dual timelines](docs/boundary-experiments.md#11-dual-timelines).
12. **Internal gaps.** `internal-train` and `internal-evaluate` compare three rounds of gap detection within a single voice. See [internal gaps](docs/boundary-experiments.md#12-internal-gaps).
13. **Jobs.** The two clients share an exclusive workspace lock and job history. In another terminal, use `jobs`, `logs <id> --lines 200` and `cancel <id>` to inspect work and request cancellation. Imports have their own log and cancel controls in the import form. Finish or cancel local work before closing the client. Section 5 covers acceptance and installation of standard model packages.

Adapt the [example profile](docs/mapping.example.json) to your subtitle conventions and check the preview before importing. Use `--fully-checked` only for fully reviewed media. Commands emit JSON on stdout and progress on stderr. The logs command prints plain text.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs workspace
pwsh ./tools.ps1 -Target Cli -ToolArgs profiles --ass data/incoming/song.ass
pwsh ./tools.ps1 -Target Cli -ToolArgs preview --ass data/incoming/song.ass --mapping-profile docs/mapping.example.json
pwsh ./tools.ps1 -Target Cli -ToolArgs import --media data/incoming/song.m4a --ass data/incoming/song.ass --title Song --mapping-profile docs/mapping.example.json --fully-checked
pwsh ./tools.ps1 -Target Cli -ToolArgs analyze --version trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs report trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs prepare --version trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs train --version trial-01 --device auto --epochs 80 --seeds 17,29,43
pwsh ./tools.ps1 -Target Cli -ToolArgs run-report trial-01
```

The launcher action `Build -Target All` compiles the applications. The CLI subcommand `build --version <new-version>` runs the full training pipeline. For separate context steps, use `context --version trial-01` and `train-context --base-version trial-01 --version trial-01-context`. The legacy entry point `pwsh ./scripts/sample-import.ps1` opens the import form. Its `Publish -RuntimeIdentifier win-x64` or `osx-arm64` action publishes the framework-dependent `AegiNext.Koumori.Tools.Cli` for .NET 10 Runtime. Pass `--project <repository-root>` when running the executable outside the repository.

### Local profiles and training baseline

Save locally writes to `data/mappings/`. Put shared profiles in `configs/mappings/`. Both clients discover JSON profiles recursively. An explicit choice takes priority, followed by a verified registration snapshot matching the ASS hash. New input requires specific styles covering more than half of the authored lines, at least one primary match and no effective conflicts. Ranking considers concrete coverage, selector specificity and the number of matching combinations, in that order. Resolve ties and weak matches manually. Wildcard-only matches never select a profile automatically. Existing registrations retain their policy until explicitly revised.

`data/quarantine.json` excludes incorrect pairs by full media SHA-256 while preserving the original archive. List required training media in `data/training-sources.json`. Assignment follows the entire source group. Prepare new features when the quarantine changes or the split no longer matches. Both files and `data/generation.json` are local. See [baseline and split audit](docs/generation-refinement.md) for the formats.

Run `check-baseline` to verify the accepted package, model lineage, historical corpus hash and current split. Extract context and start refinement as separate steps. When context is missing the desktop offers extraction first and waits for a separate action to start training. The `train` and `build` commands start fresh acoustic training and the full training pipeline respectively.

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs check-baseline --version trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs context --version trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs refine --version trial-01 --device auto --context-epochs 12
```

### Labelling and listening clips

- Profiles match `style` exactly or use `*` for any style. Omitted or null `actor` and `effect` fields are wildcards. An empty string only matches a blank field. The desktop editor displays wildcards as `*`. More exact selectors take precedence. Ties with different labels are conflicts.
- `primary` supplies training targets, `translation` associates translations with matching primary cues for the same role, `ignore` excludes nonvocal lines, and `pending` reserves decisions for review. Domains are `speech`, `singing` and `unknown`. An explicit template takes precedence over the recording domain. The importer stores a snapshot with each registration. Editing the original template leaves previous registrations intact. Unmapped, conflicting, pending and unpaired translation intervals are masked to avoid teaching false silence. Imports without a template retain the existing declaration and style fallback.
- Preparation derives training intervals directly from registered media and labels. For listening copies, select a recording in the library and export its clips, or run `pwsh ./tools.ps1 -Target Cli -ToolArgs export --version clips-01 --source-media <registered-path-or-hash>`. Omitting `--source-media` exports the entire corpus. The new directory contains paired WAV and ASS clips under `singing`, `multi` and `ordinary`. Singing takes priority. Alternating labelled speakers count as collaboration. Simultaneous cues share one clip and retain separate subtitle lines. `segments.json` preserves original times, sample coordinates and provenance. Keep exported copies out of the source library.

### Register a fully reviewed clip

```powershell
pwsh ./scripts/koumori.ps1 AddSample `
  -Video 'data/incoming/sample.mp4' `
  -Ass 'data/incoming/sample.ass' `
  -Title 'Sample' `
  -Domain speech `
  -FullyChecked
```

Without a mapping profile, use `-Domain speech` for spoken content, `singing` for vocals, or `mixed` for both. If unsure, omit `-Domain` to let the tool infer style. Explicit `speech` and `singing` values become training labels for the recording.

The tool preserves the inputs and creates a matched pair.

```text
data/source/nano/<clip-title>/
  nano_<first-12-characters-of-media-SHA256>.mp4
  nano_<first-12-characters-of-media-SHA256>.ass
```

The tool updates `data/source-manifest.json` with the source ASS, file identities, and review coverage. The registered ASS references the new media filename and preserves the subtitle events and timing. Reimporting identical content reuses the existing copy.

### Register a partially reviewed clip

Save the reviewed ranges as JSON in seconds. Each range must fall within the actual media duration.

```json
[
  {"start": 0.0, "end": 60.0},
  {"start": 90.0, "end": 120.0}
]
```

Save the example as `data/incoming/checked-ranges.json` and pass it with `-CheckedRanges`.

```powershell
pwsh ./scripts/koumori.ps1 AddSample `
  -Video 'data/incoming/sample.mp4' `
  -Ass 'data/incoming/sample.ass' `
  -Title 'Sample' `
  -Domain mixed `
  -CheckedRanges 'data/incoming/checked-ranges.json'
```

The training pipeline treats regions outside the reviewed ranges as unknown and excludes them from negative labels.

### Replace a registered ASS

Provide the revised ASS for the same media, pass `-ReplaceAss`, and declare the reviewed ranges again. The tool archives the original ASS, its review coverage, and its provenance.

```powershell
pwsh ./scripts/koumori.ps1 AddSample `
  -Video 'data/incoming/sample.mp4' `
  -Ass 'data/incoming/sample-revised.ass' `
  -Title 'Sample' `
  -Domain speech `
  -FullyChecked -ReplaceAss
```

Use the import workflow to add files to `data/source/`. The data checks require all media and ASS files in that directory to be registered in pairs, with matching hashes and no duplicates.

## 3. Analyze and train

Use a **new version name** each time you add samples, revise an ASS file, or change training parameters.

```powershell
$version = 'dataset-001'

# Check pairs, media, ASS files, and review coverage, then show data statistics.
pwsh ./scripts/koumori.ps1 Analyze -Version $version

# Preview the steps without creating directories or starting training.
pwsh ./scripts/koumori.ps1 Build -Version $version -WhatIf

# Run data preparation, base training, context preparation, and contextual training.
pwsh ./scripts/koumori.ps1 Build -Version $version
```

`Analyze` can inspect small sets of samples before splitting the data or extracting audio. `Build` runs the full workflow.

1. Check source files and review coverage.
2. Extract 16 kHz mono audio aligned to the start of each recording, audit audio fingerprints for shared sources, and split the corpus into training, validation, and test sets.
3. Compute spectrogram energy, waveform energy, and spectral change features. Compute normalization statistics from the training set alone.
4. Run a 100-step capacity check on actual training windows. Train with multiple seeds, select the base model using the validation set, and export a candidate.
5. Prepare the verified Whisper-small encoder and extract context for the training and validation sets.
6. Train the contextual branch from the base model trained on the same new data. Write the results to `artifacts/runs/<version>-context/`.

Base training uses three seeds by default, with up to 80 epochs and early stopping after 10 epochs without improvement. Contextual training defaults to 12 epochs with a patience of 8. The pipeline selects CUDA, MPS, or CPU automatically. Use `-Device cpu`, `mps`, or `cuda` to select a device explicitly.

```powershell
pwsh ./scripts/koumori.ps1 Build -Version 'dataset-002' `
  -Device mps -Seeds '17,29,43' -Epochs 80 -Patience 10 -BatchSize 8
```

The default split requires at least **11 independent source groups**. You can append samples to an existing corpus. For a new corpus, start with `AddSample` and `Analyze` to collect and check samples. The fingerprint audit groups excerpts from the same recording together.

Training and model selection use the training and validation sets, with the test set held out. Install a candidate separately after accepting it. If the contextual branch yields no improvement, `contextual-summary.json` records `parent_retained` and the base candidate remains available.

## 4. Run a single stage

```powershell
$version = 'dataset-001'

# Split the corpus and prepare audio and 82-dimensional features.
pwsh ./scripts/koumori.ps1 Prepare -Version $version

# Check capacity, train the base model with multiple seeds, and export an ONNX candidate.
pwsh ./scripts/koumori.ps1 Train -Version $version

# Prepare Whisper context for the same version.
pwsh ./scripts/koumori.ps1 Context -Version $version

# Use BaseVersion for the base model and a separate Version for the contextual model.
pwsh ./scripts/koumori.ps1 TrainContext `
  -BaseVersion $version -Version "$version-context"
```

After adding data, start with `Prepare` to recompute acoustic features and training-set normalization. Each model package is tied to the corpus it was trained on. Both `Build` and the `BaseVersion` workflow above use a base model trained on the same new data as the contextual model. You can reuse the verified, fixed Whisper encoder across corpora.

To resume an interrupted run, repeat the same command with the same inputs, parameters, and training source code. Use a new version when any of those changes to preserve the previous checkpoints.

## 5. Preview, accept, and install in AegiNext

After training, check `artifacts/runs/<version>/validation.json` or the contextual run's `contextual-summary.json`. The candidate packages are available at these paths.

- Base model: `artifacts/runs/<version>/package/`.
- Contextual model: `artifacts/runs/<version>-context/package/` when contextual training selects a candidate.

Select the candidate directory in AegiNext's automatic timing settings and review the timing against the audio. Once you confirm it works for your subtitle production, accept it.

```powershell
pwsh ./scripts/koumori.ps1 Accept `
  -Package 'artifacts/runs/dataset-001-context/package' `
  -Version 'dataset-001-approved' `
  -Reason 'Reviewed speech and singing clips. The timing meets current production needs.'
```

`Accept` records your approval, creates a separate accepted version, validates and archives it in `artifacts/models/<accepted-version>/`, then installs it in `artifacts/model/`. Acceptance preserves the original model weights, decoder parameters, and training and evaluation records. It moves the previous model into `artifacts/model.previous/` and rolls back if installation fails.

Use `Install` to switch to an existing accepted version.

```powershell
pwsh ./scripts/koumori.ps1 Install -Package 'artifacts/models/dataset-001-approved'
pwsh ./scripts/koumori.ps1 Status
```

Set the model directory in AegiNext to this repository's **`artifacts/model/`** so the application uses that path across model updates.

1. In **Settings → Speech analysis**, enable Koumori and select the folder containing its `manifest.json`.
2. Turn on **Smart snapping** in the timeline toolbar. Drag a subtitle start or end to snap it to the corresponding candidate boundary.
3. Open **View → Speech analysis → Automatic timing** (second tab), analyze the current media, review the suggested intervals, and add the subtitle cues.

With the model enabled, opening a project with audio starts analysis in the background. You can follow its progress in the task center. The current `2026.10.25.14` model is an eight-file schema 3 package. `model.onnx` generates timing intervals and `snap-model.onnx` provides snapping candidates. Both share a Whisper encoder. Use an AegiNext build that supports schema 3.

## Speaker recognition

Open **View → Speech analysis → Speaker recognition** (first tab). The desktop and MCP use the same analysis. Koumori supplies timing candidates, Nemotron 3 detects speaker activity and overlap, CAM++ matches voices and clusters unknown speakers, and SOND + SV scores overlapping candidates. Listen to the original mix for review. Transcription is a separate Whisper task.

### Install the runtime models

Use a compatible AegiNext build and the `AegiNext-Speech-Models-v1.0.0.zip` asset from the model release. Extract the ZIP to a new folder. The four model folders must remain separate. In **Settings → Speech analysis**, enable Koumori and select the complete `models/koumori` directory. Under **Manage models…**, import the remaining files.

| Model category | Files under `models/` |
| --- | --- |
| Speaker segmentation | `nemotron3/nemotron3-diar-step-offline.onnx` |
| Speaker identification | `campplus-zh-en/embedding.onnx` |
| Overlapping speech | Select `sond/sond.onnx` and `sond/sv.onnx` together |

Nemotron 3 and SOND + SV require write access to the application directory. CAM++ is installed per user. The four groups are checked even for audio with no overlap. Speaker recognition uses the configured Koumori device and runs the other three groups on CPU. The optional `voices/nano-v2.aegivoice` contains speaker embeddings without recordings. To use it, import it in the resource library and apply the imported model in the nano voice library.

Optionally specify the total number of speakers, including unknown speakers, for a second clustering pass. One person can have several acoustic centers. Select likely speakers to limit library matching. An empty selection uses the entire library. Unmatched speakers can form anonymous groups.

For MCP, pass `expectedSpeakerCount` and `rosterRoleIds` to `run_speaker_analysis` as needed. Get role UUIDs from `list_speaker_profiles`. A current `timingResultId` can be reused if it covers the range. Check `timingMode` for `koumori_joint` and `get_speaker_evidence` for `overlapEvidence`. Remove `targetRoleIds` and `extractOverlaps: true` from older integrations. To see one person's turns, filter `get_speaker_result` by `speakerId`.

### Build and verify the model release

After setup, run the following commands from the repository root. Use the `models` directory of an extracted, verified bundle as input. Each directory must include the licenses and metadata listed in the [release manifest](src/koumori/speech_models/manifest.json). For an updated release, reconcile the ONNX file names, sizes and SHA-256 values with `src/AegiNext.Speech/Models/SpeakerModelCatalog.cs` in the desktop repository. Update the release version and installation notes together. The original `Accept` and `Install` commands continue to manage only the timing model.

To reproduce the release with the optional voice profile, place the exported `nano-v2.aegivoice` under `artifacts/speech-input/voices/`. Omit `--voice` for a model-only bundle. The command accepts only the pinned export and never scans the local voice library.

```powershell
pwsh ./scripts/run.ps1 koumori speech build --models artifacts/speech-input/models --voice artifacts/speech-input/voices/nano-v2.aegivoice --output artifacts/speech-releases/speaker-v1.0.0/upload
pwsh ./scripts/run.ps1 koumori speech verify artifacts/speech-releases/speaker-v1.0.0/upload/AegiNext-Speech-Models-v1.0.0.zip
```

The output directory must be new. The command checks the packaged files against the pinned manifest before publishing the local directory. Only the ZIP and `SHA256SUMS.txt` are release assets. Pass `--sha256` with the published ZIP digest to verify a download. These commands do not upload anything or change the installed models.

## Directory reference

| Path | Contents |
| --- | --- |
| `configs/corpus.json` | Source paths, source groups, and split parameters |
| `data/source/nano/` | Registered media and ASS pairs with matching basenames |
| `data/source-manifest.json` | Pairs, hashes, provenance, and reviewed or unknown ranges |
| `data/source-provenance/` | Traceable copies of imported originals and revisions |
| `data/annotations/<media_sha256>/` | Human acoustic labels and training review decisions |
| `artifacts/experiments/<version>-phrases/` | Review queue and phrase experiment reports |
| `artifacts/experiments/<version>-boundaries/` | Boundary reports, frozen predictions and optional replays |
| `artifacts/experiments/<version>-ranking/` | Candidate ranking reports, development predictions for three seeds and historical regression results |
| `artifacts/experiments/<version>-vocal/` | Vocal event trials, ranking source ID, frozen predictions and diagnostics for missed phrases |
| `artifacts/experiments/<version>-pairs/` | Pause trials, vocal trial ID, source-based calibration and candidate scores |
| `.agents/skills/aeginext-koumori-import/` | Sample import skill discovered from the repository |
| `tools/AegiNext.Koumori.Tools.sln` | Training manager, shared core and tests |
| `artifacts/workflow/jobs/` | Workspace jobs and logs |
| `artifacts/segments/<version>/` | Listening copies and original times |
| `artifacts/sample-import/logs/` | Desktop and terminal import logs |
| `artifacts/tools/sample-import/` | Published Windows x64 and macOS arm64 terminal tools |
| `artifacts/analyses/<version>/` | Quick data analysis reports |
| `artifacts/corpora/<version>/` | Full data audit, split manifests, and aligned PCM audio |
| `artifacts/prepared/<version>/` | Acoustic features and training-set normalization |
| `artifacts/context/<version>/` | Fixed encoder and cached training and validation context |
| `artifacts/runs/<version>/` | Configuration, checkpoints, validation reports, and model candidates |
| `artifacts/model/` | Currently installed model |
| `artifacts/model.previous/` | Previous model |
| `artifacts/models/<version>/` | Archived, immutable model versions |

## Apple Neural Engine encoder candidates

On macOS with Xcode and the pinned Whisper encoder dependencies installed, build a compact Core ML program directly from the verified Whisper-small checkpoint. The model keeps Float32 input `mel` `[1,80,3000]` and output `hidden` `[1,1500,768]`, with FP16 computation and optional FP32 operators. Install the export-only Core ML dependency separately from the training environment.

```sh
uv pip install --target .cache/coreml-export --python .venv/bin/python coremltools==9.0
.venv/bin/python -c 'import sys; sys.path.append(".cache/coreml-export"); from koumori.ml.coreml_native_export import main; main()' \
  --package artifacts/model --checkpoint .cache/whisper/small.pt \
  --output artifacts/models/mobile-acceleration-2026.10.25.14/coreml-native --preserve-op layer_norm
```

The exporter verifies the base graph and checkpoint, compiles for iOS 26.0 and records the checksum of every file in `encoder.mlmodelc` in `variant.json`. Exported directories have `validationStatus: candidate` until numerical and complete-audio quality comparisons and device performance measurements qualify them for deployment.

Use the same export environment to compare complete recordings against the frozen CPU package. Repeat `--audio` for additional recordings and pass `--recordings-index` and `--segments-index` to compare human-reviewed boundaries. `--profile` includes Core ML's preferred compute device assignments and estimated costs on the current Mac.

```sh
.venv/bin/python -c 'import sys; sys.path.append(".cache/coreml-export"); from koumori.ml.acceleration_validation import main; main()' \
  --package artifacts/model --variant artifacts/models/mobile-acceleration-2026.10.25.14/coreml-native \
  --audio /path/to/audio.wav --provider coreml-native --cache .cache/coreml-validation --profile \
  --report artifacts/models/mobile-acceleration-2026.10.25.14/coreml-native-regression.json
```

## Advanced commands and notes

Use `-WhatIf` to preview tasks. Run lower-level commands through the local PowerShell environment wrapper.

```powershell
pwsh ./scripts/run.ps1 koumori ml --help
pwsh ./scripts/run.ps1 python -m koumori.data.register --help
pwsh ./scripts/run.ps1 pytest
```

- [Incremental timing refinement and project regression](docs/generation-refinement.md) covers source isolation, frozen snapping, matched experiments and export checks.
- Fixed generation graph, endpoint training, and native comparisons. [Endpoint training and the dual-purpose model (Chinese)](docs/generation-snap-training.md)
- How the Whisper encoder and acoustic branch are combined. [Contextual model architecture (Chinese)](docs/contextual-model-v2.md)
- Past experiments, metrics, and validation records. [Training optimization (Chinese)](docs/training-optimization-20261025.md), [Model history and results (Chinese)](docs/model-history.md)
