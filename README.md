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

Koumori trains AegiNext's automatic timing and smart snapping models on manually reviewed ASS subtitles and their matching video audio. It learns how the original subtitles were timed, including cue breaks, gaps, and overlaps. Its output consists of subtitle time intervals.

The current accepted model is **2026.10.25.14**. It is installed in `artifacts/model/`, with the previous version in `artifacts/model.previous/`. The model supports Windows x64 and macOS on Apple Silicon.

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

You can stage a video and its matching reviewed ASS file in `data/incoming/`. Register the pair so the import tool can copy the files, standardize their names, compute hashes, and update the manifest.

### Import with the Codex skill

Codex discovers the repository's [sample import skill](.agents/skills/aeginext-koumori-import/SKILL.md) from `.agents/skills/aeginext-koumori-import/`. Describe the files and the ranges you reviewed.

```text
$aeginext-koumori-import Import data/incoming/sample.mp4 and its matching ASS.
The title is “Sample”, the content is speech, and I reviewed the entire clip.
```

The skill runs `AddSample`. Start training separately. If you reviewed only part of the clip, provide the reviewed ranges or a JSON file. To revise a registered ASS file, explicitly request a replacement.

Anyone with the full repository, including `.agents/skills/`, can use the skill. If the skill list has yet to refresh, restart Codex. Install it under `~/.agents/skills/` only if you need it across multiple projects.

### Import with the Terminal.Gui tool

Install the **.NET 10 SDK**, then run the tool in an interactive terminal.

```powershell
pwsh ./scripts/sample-import.ps1

# Prefill both paths, then confirm review coverage and run the import in the form.
pwsh ./scripts/sample-import.ps1 `
  -Video 'data/incoming/sample.mp4' -Ass 'data/incoming/sample.ass'
```

The form lets you select files, set the title and content type, declare full or partial review coverage, and choose whether to replace a registered ASS file. It also shows live logs and lets you cancel. When you select just one file, the tool looks for a unique match with the same basename in that directory. You must explicitly declare review coverage before importing.

Run the tool in an interactive terminal such as Terminal, iTerm2, or Windows Terminal. You can paste paths into the form. Dragging files into the terminal inserts their paths at the current input.

```powershell
# Build only.
pwsh ./scripts/sample-import.ps1 Build

# Publish framework-dependent builds for users with the .NET 10 Runtime installed.
pwsh ./scripts/sample-import.ps1 Publish -RuntimeIdentifier win-x64
pwsh ./scripts/sample-import.ps1 Publish -RuntimeIdentifier osx-arm64
```

Published builds go to `artifacts/tools/sample-import/<platform>/build-<ID>/`. Run `koumori-sample-import.exe` on Windows or `./koumori-sample-import` on macOS from a terminal. If the tool is outside the repository, pass `--project <repository-root>`. Users still need this repository and the PowerShell, uv, and FFmpeg environment described above. Logs are written to `artifacts/sample-import/logs/`. Publish targets are Windows x64 and macOS Apple Silicon.

You can also register samples directly from the command line.

### Register a fully reviewed clip

```powershell
pwsh ./scripts/koumori.ps1 AddSample `
  -Video 'data/incoming/sample.mp4' `
  -Ass 'data/incoming/sample.ass' `
  -Title 'Sample' `
  -Domain speech `
  -FullyChecked
```

Use `-Domain speech` for spoken content, `singing` for vocals, or `mixed` for both. If unsure, omit `-Domain` to let the tool infer style. Explicit `speech` and `singing` values become training labels for the recording.

The tool preserves the inputs and creates a matched pair.

```text
data/source/nano/<clip-title>/
  nano_<first-12-characters-of-video-SHA256>.mp4
  nano_<first-12-characters-of-video-SHA256>.ass
```

The tool updates `data/source-manifest.json` with the source ASS, file identities, and review coverage. The registered ASS references the new media filename and preserves the subtitle events and timing. Reimporting identical content reuses the existing copy.

### Register a partially reviewed clip

Save the reviewed ranges as JSON in seconds. Each range must fall within the actual video duration.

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

Provide the revised ASS for the same video, pass `-ReplaceAss`, and declare the reviewed ranges again. The tool archives the original ASS, its review coverage, and its provenance.

```powershell
pwsh ./scripts/koumori.ps1 AddSample `
  -Video 'data/incoming/sample.mp4' `
  -Ass 'data/incoming/sample-revised.ass' `
  -Title 'Sample' `
  -Domain speech `
  -FullyChecked -ReplaceAss
```

Use the import workflow to add files to `data/source/`. The data checks require all video and ASS files in that directory to be registered in pairs, with matching hashes and no duplicates.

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
2. Extract 16 kHz mono audio aligned to the start of each video, audit audio fingerprints for shared sources, and split the corpus into training, validation, and test sets.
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

1. Enable the local model in **Settings → Automatic timing**.
2. Turn on **Smart snapping** in the timeline toolbar. Drag a subtitle start or end to snap it to the corresponding candidate boundary.
3. Open **Subtitles → Automatic timing…**, analyze the current media, review the suggested intervals, and add the subtitle cues.

With the model enabled, opening a project with audio starts analysis in the background. You can follow its progress in the task center. The current `2026.10.25.14` model is an eight-file schema 3 package. `model.onnx` generates timing intervals and `snap-model.onnx` provides snapping candidates. Both share a Whisper encoder. Use an AegiNext build that supports schema 3.

## Directory reference

| Path | Contents |
| --- | --- |
| `configs/corpus.json` | Source paths, source groups, and split parameters |
| `data/source/nano/` | Registered video and ASS pairs with matching basenames |
| `data/source-manifest.json` | Pairs, hashes, provenance, and reviewed or unknown ranges |
| `data/source-provenance/` | Traceable copies of imported originals and revisions |
| `.agents/skills/aeginext-koumori-import/` | Sample import skill discovered from the repository |
| `tools/Koumori.SampleImport/` | Terminal.Gui import tool |
| `artifacts/sample-import/logs/` | Terminal import logs |
| `artifacts/tools/sample-import/` | Published Windows x64 and macOS arm64 terminal tools |
| `artifacts/analyses/<version>/` | Quick data analysis reports |
| `artifacts/corpora/<version>/` | Full data audit, split manifests, and aligned PCM audio |
| `artifacts/prepared/<version>/` | Acoustic features and training-set normalization |
| `artifacts/context/<version>/` | Fixed encoder and cached training and validation context |
| `artifacts/runs/<version>/` | Configuration, checkpoints, validation reports, and model candidates |
| `artifacts/model/` | Currently installed model |
| `artifacts/model.previous/` | Previous model |
| `artifacts/models/<version>/` | Archived, immutable model versions |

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
