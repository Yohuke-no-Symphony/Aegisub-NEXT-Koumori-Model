from pathlib import Path

import pytest

from koumori.ml import __main__ as module


@pytest.mark.parametrize("command", ["prepare-end-head", "probe-end-head", "train-end-head"])
def test_frozen_end_head_commands_keep_explicit_sources_and_guarded_defaults(monkeypatch, command):
    captured = {}

    def run(*args, **kwargs):
        captured.update(args=args, kwargs=kwargs)
        return {"complete": True, "recordings": [], "status": "parent_retained"}

    name = {"prepare-end-head": "prepare_end_head_cache", "probe-end-head": "probe_end_head",
            "train-end-head": "train_end_head"}[command]
    monkeypatch.setattr(module, name, run)
    arguments = ["koumori.ml", command, "--prepared", "prepared", "--output", "output"]
    if command == "prepare-end-head":
        arguments += ["--context-root", "context", "--initial-context-package", "parent"]
    elif command == "probe-end-head":
        arguments += ["--end-cache", "cache", "--feedback-manifest", "feedback.json"]
    else:
        arguments += ["--end-cache", "cache", "--context-root", "context", "--version", "end-test",
                      "--feedback-manifest", "feedback.json", "--capability-report", "capacity.json"]
    monkeypatch.setattr("sys.argv", arguments)
    module.main()
    assert captured["kwargs"]["device"] == "cpu"
    if command == "train-end-head":
        assert captured["args"] == (Path("cache"), Path("prepared"), Path("context"), Path("output"))
        assert captured["kwargs"]["capability_report"] == Path("capacity.json")
        assert captured["kwargs"]["objective"] == "localized"
        assert captured["kwargs"]["batch_size"] == 32
        assert captured["kwargs"]["epochs"] == 16
    elif command == "probe-end-head":
        assert captured["args"] == (Path("cache"), Path("prepared"), Path("output"), Path("feedback.json"))
        assert captured["kwargs"]["steps"] == 200
    else:
        assert captured["args"] == (Path("prepared"), Path("context"), Path("parent"), Path("output"))
