#!/usr/bin/env python3
"""Canonical training entry point; never writes an untrained placeholder checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from osv.training.pipeline import run_canonical_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/select/evaluate one canonical OSV run")
    parser.add_argument("--config", default="configs/canonical/cedar.yaml")
    parser.add_argument("--split", help="Canonical split JSON; required outside smoke mode")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-root")
    args = parser.parse_args()
    result = run_canonical_experiment(
        str(REPO_ROOT), str((REPO_ROOT / args.config).resolve()), split_path=args.split,
        smoke=args.smoke, output_root=args.output_root, command_line=sys.argv)
    print(json.dumps({key: result[key] for key in ("status", "run_dir", "checkpoint", "raw_scores")}, indent=2))


if __name__ == "__main__":
    main()
