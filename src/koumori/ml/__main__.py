"""CLI for reproducible fixtures, corpus preparation, training, and export."""

import argparse
import json
from pathlib import Path

import torch

from ..data.quarantine import Quarantine, check_prepared, managed_project
from ..data.splits import training_sources, verify_training_sources
from .contextual_calibration import calibrate_contextual_run
from .contextual_training import train_contextual
from .data import load_corpus, prepare_features
from .end_head_cache import prepare_end_head_cache
from .end_head_probe import probe_end_head
from .end_head_training import train_end_head
from .export import create_fixture
from .frontend import make_frontend, save_json
from .generation_cli import register_generation_commands
from .generation_snap_build import build_generation_snap
from .generation_snap_parity import create_generation_snap_parity
from .model import (
    CONFIDENT_TEACHER_SENTENCE_OBJECTIVE,
    LOSS_OBJECTIVE,
    LOSS_OBJECTIVES,
    REFINEMENT_LOSS_OBJECTIVES,
    REGULARIZED_SENTENCE_OBJECTIVE,
)
from .pipeline import run_pipeline
from .refine import refine
from .train import export_validation_candidate, finalize, real_overfit, train


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m koumori.ml")
    commands = parser.add_subparsers(dest="command", required=True)
    register_generation_commands(commands)
    fixture = commands.add_parser("fixture")
    fixture.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--root", type=Path, default=Path.cwd())
    prepare.add_argument("--recordings", type=Path, required=True)
    prepare.add_argument("--segments", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    overfit = commands.add_parser("overfit")
    overfit.add_argument("--prepared", type=Path, required=True)
    overfit.add_argument("--output", type=Path, required=True)
    overfit.add_argument("--steps", type=int, default=100)
    overfit.add_argument("--device", default="mps")
    overfit.add_argument("--loss-objective", choices=LOSS_OBJECTIVES, default=LOSS_OBJECTIVE)
    training = commands.add_parser("train")
    training.add_argument("--prepared", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--seeds", default="17,29,43")
    training.add_argument("--epochs", type=int, default=80)
    training.add_argument("--patience", type=int, default=10)
    training.add_argument("--batch-size", type=int, default=8)
    training.add_argument("--device", default="mps")
    training.add_argument("--version", help="Model version recorded in checkpoints, exports and manifests.")
    training.add_argument("--loss-objective", choices=LOSS_OBJECTIVES, default=LOSS_OBJECTIVE)
    training.add_argument("--epoch-samples", type=int, default=0,
                          help="Explicit draws per sampling epoch; 0 uses the full training-window count.")
    final = commands.add_parser("finalize", help="Explicitly freeze selected model, evaluate test, and export.")
    final.add_argument("--prepared", type=Path, required=True)
    final.add_argument("--run", type=Path, required=True)
    final.add_argument("--device", default="mps")
    final.add_argument("--version")
    final.add_argument("--historical-test", action="store_true", help="Report seen-source regression, never independent acceptance.")
    candidate = commands.add_parser("export-candidate", help="Export the selected validation-only experimental package.")
    candidate.add_argument("--prepared", type=Path, required=True)
    candidate.add_argument("--run", type=Path, required=True)
    candidate.add_argument("--device", default="mps")
    refinement = commands.add_parser("refine", help="Refine trained weights with guarded validation and parent fallback.")
    refinement.add_argument("--prepared", type=Path, required=True)
    refinement.add_argument("--initial-package", type=Path, required=True)
    refinement.add_argument("--output", type=Path, required=True)
    refinement.add_argument("--version", required=True)
    refinement.add_argument("--epochs", type=int, default=8)
    refinement.add_argument("--patience", type=int, default=4)
    refinement.add_argument("--batch-size", type=int, default=8)
    refinement.add_argument("--epoch-samples", type=int, default=2048)
    refinement.add_argument("--learning-rate", type=float, default=1e-4)
    refinement.add_argument("--seed", type=int, default=17)
    refinement.add_argument("--device", default="mps")
    refinement.add_argument("--loss-objective", choices=REFINEMENT_LOSS_OBJECTIVES, default=CONFIDENT_TEACHER_SENTENCE_OBJECTIVE)
    refinement.add_argument("--hard-weight", type=float, default=1.0)
    refinement.add_argument("--teacher-weight", type=float, default=1.0)
    refinement.add_argument("--replay-manifest", type=Path, help="Reviewed training segment IDs bound to this corpus hash.")
    refinement.add_argument("--replay-fraction", type=float, default=0.0)
    refinement.add_argument("--calibrate-generation", action="store_true",
                            help="Calibrate only generation thresholds on validation; keep inherited snap thresholds.")
    contextual = commands.add_parser("train-context", help="Train a frozen-encoder correction with validation and feedback guards.")
    contextual.add_argument("--prepared", type=Path, required=True)
    contextual.add_argument("--context-root", type=Path, required=True)
    contextual.add_argument("--initial-package", type=Path, required=True)
    contextual.add_argument("--initial-context-package", type=Path,
                            help="Verified schema-2 parent whose complete trained fusion weights initialize this run.")
    contextual.add_argument("--output", type=Path, required=True)
    contextual.add_argument("--version", required=True)
    contextual.add_argument("--epochs", type=int, default=12)
    contextual.add_argument("--patience", type=int, default=8)
    contextual.add_argument("--batch-size", type=int, default=8)
    contextual.add_argument("--epoch-samples", type=int, default=0)
    contextual.add_argument("--learning-rate", type=float, default=1e-3)
    contextual.add_argument("--local-learning-rate", type=float, default=0.0)
    contextual.add_argument("--seed", type=int, default=17)
    contextual.add_argument("--device", default="mps")
    contextual.add_argument("--loss-objective", choices=LOSS_OBJECTIVES, default=REGULARIZED_SENTENCE_OBJECTIVE)
    contextual.add_argument("--hard-weight", type=float, default=0.1)
    contextual.add_argument("--context-width", type=int, default=64)
    contextual.add_argument("--overfit-steps", type=int, default=100)
    contextual.add_argument("--replay-manifest", type=Path)
    contextual.add_argument("--replay-fraction", type=float, default=0.0)
    contextual.add_argument("--acceptance-manifest", type=Path)
    contextual.add_argument("--no-calibrate-generation", action="store_false", dest="calibrate_generation")
    contextual.add_argument("--calibrate-snap", action="store_true",
                            help="Calibrate the finite validation snap grid before generation selection and early stopping.")
    contextual.add_argument("--guard-actual-quality", action="store_true",
                            help="Require actual snap, micro recall and per-recording guards against the contextual parent.")
    calibration = commands.add_parser("calibrate-context", help="Calibrate completed fusion checkpoints with full CPU ORT verification.")
    calibration.add_argument("--prepared", type=Path, required=True)
    calibration.add_argument("--context-root", type=Path, required=True)
    calibration.add_argument("--initial-package", type=Path, required=True)
    calibration.add_argument("--source-run", type=Path, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    calibration.add_argument("--version", required=True)
    calibration.add_argument("--epoch-numbers", type=lambda value: [int(item) for item in value.split(",")],
                             help="Explicit checkpoint IDs separated by commas; defaults to every completed epoch.")
    calibration.add_argument("--acceptance-manifest", type=Path, required=True)
    calibration.add_argument("--device", choices=["cpu"], default="cpu")
    end_cache = commands.add_parser("prepare-end-head", help="Cache fixed parent features without reading test audio.")
    end_cache.add_argument("--prepared", type=Path, required=True)
    end_cache.add_argument("--context-root", type=Path, required=True)
    end_cache.add_argument("--initial-context-package", type=Path, required=True)
    end_cache.add_argument("--output", type=Path, required=True)
    end_cache.add_argument("--device", default="cpu")
    end_probe = commands.add_parser("probe-end-head", help="Check real train endpoint capacity before full training.")
    end_probe.add_argument("--end-cache", type=Path, required=True)
    end_probe.add_argument("--prepared", type=Path, required=True)
    end_probe.add_argument("--output", type=Path, required=True)
    end_probe.add_argument("--feedback-manifest", type=Path, required=True)
    end_probe.add_argument("--device", default="cpu")
    end_probe.add_argument("--steps", type=int, default=200)
    end_train = commands.add_parser("train-end-head", help="Train only terminal output deltas with full upgrade guards.")
    end_train.add_argument("--end-cache", type=Path, required=True)
    end_train.add_argument("--prepared", type=Path, required=True)
    end_train.add_argument("--context-root", type=Path, required=True)
    end_train.add_argument("--output", type=Path, required=True)
    end_train.add_argument("--version", required=True)
    end_train.add_argument("--feedback-manifest", type=Path, required=True)
    end_train.add_argument("--capability-report", type=Path, required=True)
    end_train.add_argument("--learning-rate", type=float, default=0.001)
    end_train.add_argument("--seed", type=int, default=17)
    end_train.add_argument("--epochs", type=int, default=16)
    end_train.add_argument("--patience", type=int, default=6)
    end_train.add_argument("--batch-size", type=int, default=32)
    end_train.add_argument("--device", default="cpu")
    end_train.add_argument("--objective", choices=["bce", "localized"], default="localized")
    end_train.add_argument("--localization-weight", type=float, default=0.05)
    end_train.add_argument("--capture-weight", type=float, default=0.05)
    end_train.add_argument("--teacher-weight", type=float, default=0.25)
    generation_snap = commands.add_parser("build-generation-snap", help="Export a trained end checkpoint with preserved generation and full paired ORT guards.")
    generation_snap.add_argument("--end-cache", type=Path, required=True)
    generation_snap.add_argument("--prepared", type=Path, required=True)
    generation_snap.add_argument("--checkpoint", type=Path, required=True)
    generation_snap.add_argument("--output", type=Path, required=True)
    generation_snap.add_argument("--version", required=True)
    generation_snap.add_argument("--feedback-manifest", type=Path, required=True)
    generation_snap.add_argument("--snap-end-threshold", type=float, default=.25)
    generation_snap_parity = commands.add_parser("parity-generation-snap", help="Generate native references from real validation PCM and both deployed heads.")
    generation_snap_parity.add_argument("--package", type=Path, required=True)
    generation_snap_parity.add_argument("--end-cache", type=Path, required=True)
    generation_snap_parity.add_argument("--prepared", type=Path, required=True)
    generation_snap_parity.add_argument("--output", type=Path, required=True)
    generation_snap_parity.add_argument("--recording-id", default="rec_3e5d796c6bbbfcb4")
    pipeline = commands.add_parser("pipeline", help="Prepare, train, evaluate and deliver a version to artifacts/model.")
    pipeline.add_argument("--version", required=True)
    pipeline.add_argument("--config", type=Path)
    pipeline.add_argument("--device", default="mps")
    pipeline.add_argument("--seeds", default="17,29,43")
    pipeline.add_argument("--epochs", type=int, default=80)
    pipeline.add_argument("--patience", type=int, default=10)
    pipeline.add_argument("--batch-size", type=int, default=8)
    pipeline.add_argument("--loss-objective", choices=LOSS_OBJECTIVES, default=LOSS_OBJECTIVE)
    args = parser.parse_args()
    if (hasattr(args, "prepared") and args.prepared.is_dir()
            and args.command not in ("audit-splits", "parity-generation-snap")):
        check_prepared(args.prepared)
    torch.set_num_threads(4)
    if hasattr(args, "execute_generation"):
        result = args.execute_generation(args)
    elif args.command == "fixture":
        result = create_fixture(args.output)
    elif args.command == "prepare":
        project = managed_project(args.output, managed_project(args.root, args.root))
        quarantine = Quarantine.read(project)
        summary = args.root / "artifacts/reports/corpus_summary.json"
        quarantine.check_identity(json.loads(summary.read_bytes()) if summary.exists() else {})
        if (args.output / "corpus.json").exists():
            check_prepared(args.output, project)
        recordings = load_corpus(args.root, args.recordings, args.segments)
        quarantine.check_recordings(recordings)
        verify_training_sources(recordings, training_sources(project))
        frontend = prepare_features(recordings, make_frontend(), args.output / "features")
        quarantine.check_current()
        save_json(args.output / "corpus.json", {"schema_version": 1, "recordings": recordings, **quarantine.metadata()})
        save_json(args.output / "frontend.json", frontend)
        result = {"recordings": len(recordings), "slots": max(3, max(item["capacity"] for item in recordings))}
    elif args.command == "overfit":
        corpus = json.loads((args.prepared / "corpus.json").read_text())
        frontend = json.loads((args.prepared / "frontend.json").read_text())
        slots = max(3, max(item["capacity"] for item in corpus["recordings"]))
        result = real_overfit(corpus["recordings"], frontend, slots, args.device, args.output, args.steps, args.loss_objective)
    elif args.command == "train":
        result = train(args.prepared, args.output, [int(seed) for seed in args.seeds.split(",")],
                       args.epochs, args.patience, args.batch_size, args.device, args.epoch_samples, args.loss_objective,
                       version=args.version)
    elif args.command == "finalize":
        result = finalize(args.prepared, args.run, args.device, version=args.version, independent_test=not args.historical_test)
    elif args.command == "export-candidate":
        result = export_validation_candidate(args.prepared, args.run, args.device)
    elif args.command == "refine":
        result = refine(args.prepared, args.initial_package, args.output, version=args.version, epochs=args.epochs,
                        patience=args.patience, batch_size=args.batch_size, epoch_samples=args.epoch_samples,
                        learning_rate=args.learning_rate, seed=args.seed, device=args.device, objective=args.loss_objective,
                        hard_weight=args.hard_weight, teacher_weight=args.teacher_weight,
                        replay_manifest=args.replay_manifest, replay_fraction=args.replay_fraction,
                        calibrate_decoder=args.calibrate_generation)
    elif args.command == "train-context":
        result = train_contextual(args.prepared, args.context_root, args.initial_package, args.output,
                                  version=args.version, epochs=args.epochs, patience=args.patience,
                                  batch_size=args.batch_size, epoch_samples=args.epoch_samples,
                                  learning_rate=args.learning_rate, local_learning_rate=args.local_learning_rate,
                                  seed=args.seed, device=args.device, objective=args.loss_objective,
                                  hard_weight=args.hard_weight, context_width=args.context_width,
                                  overfit_steps=args.overfit_steps, replay_manifest=args.replay_manifest,
                                  replay_fraction=args.replay_fraction, acceptance_manifest=args.acceptance_manifest,
                                  calibrate_decoder=args.calibrate_generation,
                                  initial_context_package=args.initial_context_package,
                                  calibrate_snap=args.calibrate_snap, guard_actual_quality=args.guard_actual_quality)
    elif args.command == "calibrate-context":
        result = calibrate_contextual_run(args.prepared, args.context_root, args.initial_package, args.source_run,
                                          args.output, version=args.version, epoch_numbers=args.epoch_numbers,
                                          acceptance_manifest=args.acceptance_manifest, device=args.device)
    elif args.command == "prepare-end-head":
        result = prepare_end_head_cache(args.prepared, args.context_root, args.initial_context_package,
                                       args.output, device=args.device)
        result = {"complete": result["complete"], "recordings": len(result["recordings"])}
    elif args.command == "probe-end-head":
        result = probe_end_head(args.end_cache, args.prepared, args.output, args.feedback_manifest,
                                device=args.device, steps=args.steps)
    elif args.command == "train-end-head":
        result = train_end_head(args.end_cache, args.prepared, args.context_root, args.output,
                                version=args.version, feedback_manifest=args.feedback_manifest,
                                capability_report=args.capability_report, learning_rate=args.learning_rate,
                                seed=args.seed, epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
                                device=args.device, objective=args.objective, localization_weight=args.localization_weight,
                                capture_weight=args.capture_weight, teacher_weight=args.teacher_weight)
    elif args.command == "build-generation-snap":
        result = build_generation_snap(args.end_cache, args.prepared, args.checkpoint, args.output,
                                       version=args.version, feedback_manifest=args.feedback_manifest,
                                       snap_end_threshold=args.snap_end_threshold)
    elif args.command == "parity-generation-snap":
        result = create_generation_snap_parity(args.package, args.end_cache, args.prepared, args.output,
                                               recording_id=args.recording_id)
    else:
        result = run_pipeline(Path(__file__).resolve().parents[3], args.version, config=args.config, device=args.device,
                              seeds=[int(seed) for seed in args.seeds.split(",")], epochs=args.epochs,
                              patience=args.patience, batch_size=args.batch_size, objective=args.loss_objective)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
