"""CLI surface for offline generation experiments. No publication or installation side effects."""

from pathlib import Path

from .generation_inputs import GenerationSources
from .generation_training import refine_generation
from .split_audit import audit_splits


def _paths(command, *names):
    for name in names:
        command.add_argument("--" + name.replace("_", "-"), type=Path, required=True)


def register_generation_commands(commands):
    audit = commands.add_parser("audit-splits", help="Audit historical leakage and build a protected split manifest.")
    _paths(audit, "previous", "prepared", "output")
    audit.add_argument("--exclude", action="append", default=[], help="Engineering recording ID or complete media SHA.")
    audit.set_defaults(execute_generation=_audit)
    refinement = commands.add_parser("refine-generation", help="Run guarded B1/B2/C1/C2 incremental experiments.")
    _paths(refinement, *GenerationSources.__annotations__, "output")
    refinement.add_argument("--device", default="mps")
    refinement.add_argument("--epochs", type=int, default=12)
    refinement.add_argument("--epoch-samples", type=int, default=2048)
    refinement.set_defaults(execute_generation=_refine)
    compare = commands.add_parser("compare-generation", help="Freeze package predictions before scoring references.")
    for name in ("package", "audio", "reference"):
        compare.add_argument("--" + name, type=Path, action="append", required=True)
    _paths(compare, "output")
    compare.set_defaults(execute_generation=_compare)
    build = commands.add_parser("build-generation-candidate", help="Verify and export a generation-only schema 3 update.")
    _paths(build, "run", "feedback_manifest", "previous_context", "output")
    build.add_argument("--version", required=True)
    build.set_defaults(execute_generation=_build)


def _audit(args):
    audit = audit_splits(args.previous, args.prepared, args.output, exclude=args.exclude)
    return {name: len(audit[name]) for name in ("train_base", "train_extended", "validation", "regression", "excluded")}


def _refine(args):
    sources = GenerationSources(**{name: getattr(args, name) for name in GenerationSources.__annotations__})
    result = refine_generation(sources, args.output, device=args.device, epochs=args.epochs,
                               epoch_samples=args.epoch_samples)
    return {key: result[key] for key in ("status", "winner", "replicated")}


def _compare(args):
    from .generation_comparison import compare_generation

    return compare_generation(args.package, args.audio, args.reference, args.output)


def _build(args):
    from .generation_candidate import build_generation_candidate

    return build_generation_candidate(args.run, args.previous_context, args.feedback_manifest, args.output,
                                      version=args.version)
