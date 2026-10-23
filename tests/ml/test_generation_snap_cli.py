from pathlib import Path

from koumori.ml import __main__ as module


def test_generation_snap_cli_requires_explicit_checkpoint_and_never_publishes(monkeypatch):
    captured = {}

    def build(*args, **kwargs):
        captured.update(args=args, kwargs=kwargs)
        return {"status": "candidate_rejected", "published": False}

    monkeypatch.setattr(module, "build_generation_snap", build)
    monkeypatch.setattr("sys.argv", [
        "koumori.ml", "build-generation-snap", "--end-cache", "cache", "--prepared", "prepared",
        "--checkpoint", "source/epochs/epoch-1.pt", "--output", "output", "--version", "dual-test",
        "--feedback-manifest", "reviewed.json"])
    module.main()
    assert captured["args"] == (Path("cache"), Path("prepared"), Path("source/epochs/epoch-1.pt"), Path("output"))
    assert captured["kwargs"] == {"version": "dual-test", "feedback_manifest": Path("reviewed.json"),
                                   "snap_end_threshold": .25}


def test_generation_snap_parity_cli_requires_explicit_model_and_project_local_output(monkeypatch):
    captured = {}

    def parity(*args, **kwargs):
        captured.update(args=args, kwargs=kwargs)
        return {"passed": True, "testDataRead": False}

    monkeypatch.setattr(module, "create_generation_snap_parity", parity)
    monkeypatch.setattr("sys.argv", [
        "koumori.ml", "parity-generation-snap", "--package", "package", "--end-cache", "cache",
        "--prepared", "prepared", "--output", "artifacts/parity"])
    module.main()
    assert captured["args"] == (Path("package"), Path("cache"), Path("prepared"), Path("artifacts/parity"))
    assert captured["kwargs"] == {"recording_id": "rec_3e5d796c6bbbfcb4"}
