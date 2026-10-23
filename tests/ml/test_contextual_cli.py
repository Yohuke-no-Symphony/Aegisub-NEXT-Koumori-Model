from pathlib import Path

from koumori.ml import __main__ as cli
from koumori.ml.model import REGULARIZED_SENTENCE_OBJECTIVE


def test_context_training_cli_preserves_feedback_and_frozen_parent_defaults(monkeypatch, capsys):
    captured = {}

    def train(*args, **kwargs):
        captured.update(kwargs)
        captured["paths"] = args
        return {"status": "parent_retained"}

    monkeypatch.setattr(cli, "train_contextual", train)
    monkeypatch.setattr("sys.argv", ["koumori.ml", "train-context", "--prepared", "prepared", "--context-root", "context",
                                    "--initial-package", "parent", "--output", "run", "--version", "context-test",
                                    "--replay-manifest", "feedback.json", "--replay-fraction", "0.02",
                                    "--acceptance-manifest", "feedback.json"])
    cli.main()
    assert captured["paths"] == (Path("prepared"), Path("context"), Path("parent"), Path("run"))
    assert captured["local_learning_rate"] == 0
    assert captured["objective"] == REGULARIZED_SENTENCE_OBJECTIVE
    assert captured["replay_fraction"] == 0.02
    assert captured["acceptance_manifest"] == Path("feedback.json")
    assert captured["calibrate_decoder"] is True
    assert captured["initial_context_package"] is None
    assert captured["calibrate_snap"] is False
    assert captured["guard_actual_quality"] is False
    assert '"status": "parent_retained"' in capsys.readouterr().out


def test_context_training_cli_preserves_explicit_warm_start_and_joint_quality_guards(monkeypatch):
    captured = {}
    monkeypatch.setattr(cli, "train_contextual", lambda *args, **kwargs: captured.update(kwargs) or {})
    monkeypatch.setattr("sys.argv", ["koumori.ml", "train-context", "--prepared", "prepared", "--context-root", "context",
                                    "--initial-package", "acoustic", "--initial-context-package", "current-contextual",
                                    "--output", "run", "--version", "warm-start", "--calibrate-snap",
                                    "--guard-actual-quality"])
    cli.main()
    assert captured["initial_context_package"] == Path("current-contextual")
    assert captured["calibrate_snap"] is True
    assert captured["guard_actual_quality"] is True


def test_context_calibration_cli_selects_explicit_checkpoint_ids_and_cpu(monkeypatch, capsys):
    captured = {}

    def calibrate(*args, **kwargs):
        captured.update(kwargs)
        captured["paths"] = args
        return {"status": "parent_retained"}

    monkeypatch.setattr(cli, "calibrate_contextual_run", calibrate, raising=False)
    monkeypatch.setattr("sys.argv", ["koumori.ml", "calibrate-context", "--prepared", "prepared", "--context-root", "context",
                                    "--initial-package", "parent", "--source-run", "source-run", "--output", "calibrated",
                                    "--version", "calibration-test", "--epoch-numbers", "6,7,11,12",
                                    "--acceptance-manifest", "feedback.json"])
    cli.main()
    assert captured["paths"] == (Path("prepared"), Path("context"), Path("parent"), Path("source-run"), Path("calibrated"))
    assert captured["epoch_numbers"] == [6, 7, 11, 12]
    assert captured["device"] == "cpu"
    assert captured["acceptance_manifest"] == Path("feedback.json")
    assert '"status": "parent_retained"' in capsys.readouterr().out
