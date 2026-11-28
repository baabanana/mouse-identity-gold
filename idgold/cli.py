"""Command line entry point: `idgold <command> ...`.

Each step lives in its own module with `add_parser(subparsers)`; the module's parser sets `func`.
"""
from __future__ import annotations

import argparse
import importlib
import sys

# (module, short description). Order is the order of the pipeline.
COMMANDS = [
    ("segments", "cut a window of visual tracks into track segments and events"),
    ("questions", "build the start-to-end questions for every event"),
    ("render", "render one clip per question"),
    ("scenes", "label each question with its region / scene"),
    ("frames", "per-frame boxes for the colour overlay and the stills"),
    ("sheets", "frame grids for the optional LLM first pass"),
    ("llm", "optional LLM first pass through the Message Batches API"),
    ("page", "build the check page"),
    ("server", "serve the check page and save progress to a file"),
    ("state", "import / convert check progress files"),
    ("merge", "merge human checks and pre-answers into the gold answers"),
    ("metrics", "tracking accuracy against the gold answers"),
    ("chain", "chain gold answers and RFID anchors into per-mouse identities"),
    ("rfid", "RFID evidence and answers for questions a person cannot judge"),
    ("coverage", "which stretches of the window are answered from 0:00 on"),
    ("chain_review", "review page for a tag on two chains at once"),
    ("blind", "blind re-answer sample and residual error estimate"),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="idgold", description="Gold-standard mouse identities at contacts and track breaks.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    for name, _ in COMMANDS:
        try:
            module = importlib.import_module(f"idgold.{name}")
        except ModuleNotFoundError as error:
            if error.name != f"idgold.{name}":
                raise
            continue  # a step that is not installed in this build
        module.add_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = args.func(args)
    return int(result or 0)


if __name__ == "__main__":
    sys.exit(main())
