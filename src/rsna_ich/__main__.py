"""Command line interface.

Usage::

    python -m rsna_ich manifest --image-root data/stage_2_train_images --labels-csv data/stage_2_train.csv
    python -m rsna_ich split --manifest data/manifest.csv --out-dir data/splits
    python -m rsna_ich train --config configs/resnet50.yaml --out-dir runs/resnet50
    python -m rsna_ich evaluate --checkpoint runs/resnet50/best.pt --csv data/splits/val.csv --out-dir runs/resnet50/eval
    python -m rsna_ich predict --checkpoint runs/resnet50/best.pt --input new_dicoms --out-csv predictions.csv
"""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from . import evaluate, manifest, predict, splits, train

COMMANDS = {
    "manifest": manifest,
    "split": splits,
    "train": train,
    "evaluate": evaluate,
    "predict": predict,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rsna-ich",
        description="Multi-label ResNet-50 classifier for intracranial hemorrhage (RSNA ICH dataset).",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True
    for name, module in COMMANDS.items():
        sub = subparsers.add_parser(name, help=module.HELP, description=module.HELP)
        module.add_args(sub)
        sub.set_defaults(func=module.run)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
