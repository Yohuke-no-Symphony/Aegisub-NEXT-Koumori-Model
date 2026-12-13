"""Run real registration, audited preparation and short training through the PowerShell plans."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(any(shutil.which(name) is None for name in ("pwsh", "uv", "ffmpeg", "ffprobe")),
                    reason="PowerShell, uv and FFmpeg are required for the real workflow smoke test")
def test_real_powershell_sample_prepare_and_training_commands_connect(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    project = tmp_path / "project 中文 空格"
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (project / "configs").mkdir(parents=True)
    (project / "configs/corpus.json").write_text(json.dumps({
        "schema_version": 1, "source_root": "../data/source", "source_manifest": "../data/source-manifest.json",
        "source_provenance_root": "..", "seed": 321, "workers": 1, "sample_rate": 16000,
        "minimum_holdout_groups": 1, "minimum_train_singing_fraction": 0,
        "split_ratios": {"train": .6, "validation": .2, "test": .2},
        "bilingual_tolerance_seconds": .1, "fingerprint_minimum_match_seconds": 20.,
        "label_policy": "checked_ass_original_editorial_intervals", "pairing_overrides": {}, "source_group_overrides": [],
    }), encoding="utf-8")
    samples = []
    for index in range(6):
        video, ass = incoming / f"clip-{index}.mkv", incoming / f"clip-{index}.ass"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=s=16x16:r=10:d=2",
            "-f", "lavfi", "-i", f"sine=frequency={300 + index * 257}:sample_rate=16000:duration=2",
            "-c:v", "ffv1", "-c:a", "pcm_s16le", str(video),
        ], check=True, capture_output=True)
        ass.write_text("[Script Info]\nScriptType: v4.00+\n[V4+ Styles]\n"
                       "Format: Name, Fontname, Fontsize\nStyle: Speech,Arial,40\n[Events]\n"
                       "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                       "Dialogue: 0,0:00:00.30,0:00:01.20,Speech,,0,0,0,,测试句\n", encoding="utf-8")
        samples.append({"Video": str(video), "Ass": str(ass), "Title": f"片段 {index}",
                        "Domain": "speech", "FullyChecked": True})
    profile = incoming / "发言模板.json"
    profile.write_text(json.dumps({"schema_version": 1, "name": "对白", "rules": [
        {"style": "Speech", "effect": "", "role": "甲", "usage": "primary", "group": False,
         "language": "zh", "domain": "speech"}]}), encoding="utf-8")
    samples[0].update(MappingProfile=str(profile), Domain="singing", AudioStreamIndex=1, UseSelectedMedia=True)
    with Path(samples[0]["Ass"]).open("a", encoding="utf-8") as stream:
        stream.write("Dialogue: 0,0:00:01.20,0:00:01.50,Speech,,0,0,0,other,待复核\n")
    definition = tmp_path / "commands.json"
    definition.write_text(json.dumps({"ProjectRoot": str(project), "Repository": str(repository), "Samples": samples}),
                          encoding="utf-8")
    driver = tmp_path / "smoke.ps1"
    driver.write_text('''param([string]$Definition)
$ErrorActionPreference = 'Stop'
$case = Get-Content -LiteralPath $Definition -Raw | ConvertFrom-Json -AsHashtable
Import-Module (Join-Path $case.Repository 'scripts/Koumori.Workflow.psm1') -Force
function Invoke-ActualPlan([string]$Task, [hashtable]$Options)
{
    $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $case.ProjectRoot -Task $Task -Options $Options)
    foreach ($step in $plan)
    {
        # Reuse the installed test toolchain while executing every Python/FFmpeg operation against the isolated project.
        $step.Arguments = @('run', '--project', $case.Repository, '--no-sync') + $step.Arguments[1..($step.Arguments.Count - 1)]
    }
    Invoke-KoumoriWorkflow -ProjectRoot $case.ProjectRoot -Plan $plan
}
foreach ($sample in $case.Samples) { Invoke-ActualPlan 'AddSample' $sample }
$options = @{ Version = 'smoke'; Device = 'cpu'; Seeds = '17'; Epochs = 1; Patience = 1; BatchSize = 2 }
Invoke-ActualPlan 'Analyze' $options
Invoke-ActualPlan 'Prepare' $options
Invoke-ActualPlan 'Train' $options
''', encoding="utf-8")
    process = subprocess.run(["pwsh", "-NoProfile", "-File", str(driver), "-Definition", str(definition)],
                             cwd=tmp_path, capture_output=True, text=True, timeout=180, check=False)
    assert process.returncode == 0, process.stdout + "\n" + process.stderr
    manifest = json.loads((project / "data/source-manifest.json").read_text())
    assert len(manifest["items"]) == 6
    corpus = json.loads((project / "artifacts/prepared/smoke/corpus.json").read_text())
    assert {record["split"] for record in corpus["recordings"]} == {"train", "validation", "test"}
    mapped = next(record for record in corpus["recordings"] if record.get("mapping_profile_name") == "对白")
    assert mapped["pending_events"] == 1 and mapped["unknown_ranges"] == [{"start": 1.2, "end": 1.5}]
    assert [(event["domain"], event["role"]) for event in mapped["segments"]] == [("speech", "甲")]
    training = json.loads((project / "artifacts/runs/smoke/configuration.json").read_text())
    assert training["seeds"] == [17] and training["max_epochs"] == 1
    candidate = json.loads((project / "artifacts/runs/smoke/package/manifest.json").read_text())
    assert candidate["training"]["trained"]
    assert candidate["training"]["corpus_sha256"] == training["corpus_sha256"]
    assert not (project / "artifacts/model").exists()
    assert not (project / "artifacts/runs/smoke/evaluation-freeze.json").exists()
    assert not (project / "artifacts/runs/smoke/test.json").exists()
