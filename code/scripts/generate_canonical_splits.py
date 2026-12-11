#!/usr/bin/env python3
"""Generate and validate the frozen canonical writer split files."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from osv.datasets.splits import generate_cedar_5fold_splits, generate_sigcomp_splits, save_split


DUTCH_OFFICIAL_TRAIN = ["001", "002", "003", "004", "006", "009", "012", "014", "015", "016"]
DUTCH_OFFICIAL_TEST = ["013"] + [f"{writer:03d}" for writer in range(17, 70)]
CHINESE_OFFICIAL_TRAIN = [f"{writer:03d}" for writer in range(1, 11)]
CHINESE_OFFICIAL_TEST = [f"{writer:03d}" for writer in range(11, 21)]


def generate(output_root: Path) -> None:
    for fold in generate_cedar_5fold_splits([str(writer) for writer in range(1, 56)], seed=42):
        save_split(fold, str(output_root / "cedar" / f"fold_{fold['fold']}.json"))
    for seed in range(42, 47):
        dutch = generate_sigcomp_splits(DUTCH_OFFICIAL_TRAIN, DUTCH_OFFICIAL_TEST, 2, seed,
                                        "ICDAR2011_Dutch")
        chinese = generate_sigcomp_splits(CHINESE_OFFICIAL_TRAIN, CHINESE_OFFICIAL_TEST, 2, seed,
                                          "ICDAR2011_Chinese")
        save_split(dutch, str(output_root / "dutch" / f"seed_{seed}.json"))
        save_split(chinese, str(output_root / "chinese" / f"seed_{seed}.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate canonical OSV writer split files")
    parser.add_argument("--output-root", default="splits/canonical")
    args = parser.parse_args()
    generate(Path(args.output_root))
    print(f"Canonical split files written to {Path(args.output_root).resolve()}")


if __name__ == "__main__":
    main()
