"""Workspace-local command dispatch without importing training dependencies for data tasks."""

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(prog="koumori", description="AegiNext corrected-ASS timing model tools")
    parser.add_argument("pipeline", choices=("data", "ml", "speech"))
    args = parser.parse_args(sys.argv[1:2])
    remaining = sys.argv[2:]
    if args.pipeline == "data":
        from .data.prepare import main as data_main

        data_main(remaining)
    elif args.pipeline == "speech":
        from .speech_models import main as speech_main

        speech_main(remaining)
    else:
        from .ml.__main__ import main as ml_main

        sys.argv = ["koumori ml", *remaining]
        ml_main()
