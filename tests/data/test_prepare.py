import json

import pytest

from koumori.data import prepare


@pytest.mark.parametrize("relative_source", [False, True])
def test_even_subframe_tail_overrun_is_not_shortened_or_supervised(tmp_path, monkeypatch, relative_source):
    source = tmp_path / "source"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    media = []
    for index in range(3):
        project = f"published/item{index}"
        directory = source / project
        directory.mkdir(parents=True)
        (directory / "【已校】checked.ass").write_text(
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Speech,,0,0,0,,first\n"
            "Dialogue: 0,0:00:03.00,0:00:04.05,Speech,,0,0,0,,tail\n",
            encoding="utf-8",
        )
        media.append({"id": f"r{index}", "project": project,
                      "media_path": str(directory / "video.mp4"), "relative_path": f"{project}/video.mp4",
                      "duration_seconds": 4.0, "size_bytes": 1, "mtime_ns": 1})
    config = workspace / "corpus.json"
    config.write_text(json.dumps({"source_root": "../source" if relative_source else str(source),
                                  "label_policy": "checked_gold", "seed": 1,
                                  "split_ratios": {"train": .8, "validation": .1, "test": .1}}))
    def inventory(root, *_):
        assert root == source
        return media
    monkeypatch.setattr(prepare, "inventory_media", inventory)
    monkeypatch.chdir(tmp_path)
    summary = prepare.prepare_corpus(config, workspace=workspace, extract=False, fingerprints=False)
    assert summary["segments"] == 3
    records = [json.loads(line) for line in (workspace / "data/manifests/recordings.jsonl").read_text().splitlines()]
    assert all(record["known_ranges"] == [{"start": 0.0, "end": 3.0}] for record in records)
    segments = [json.loads(line) for line in (workspace / "data/manifests/segments.jsonl").read_text().splitlines()]
    assert all((segment["start"], segment["end"]) == (1.0, 2.0) for segment in segments)
    issues = json.loads((workspace / "artifacts/reports/corpus_issues.json").read_text())
    assert len(issues) == 3
    assert all(issue["status"] == "available_prefix_retained" for issue in issues)
    assert all(issue["events"][0]["end"] == 4.05 for issue in issues)
