#!/usr/bin/env python3
"""Canonical transfer wrapper; delegates all execution to reproduce.py."""
import argparse, subprocess, sys
from pathlib import Path

parser = argparse.ArgumentParser(description="Run canonical transfer orchestration")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--dry-run", action="store_true")
mode.add_argument("--smoke", action="store_true")
args = parser.parse_args()
command = [sys.executable, str(Path(__file__).resolve().parents[1] / "reproduce.py"), "--experiment", "transfer-final"]
if args.dry_run:
    command.append("--dry-run")
elif args.smoke:
    command.append("--smoke")
raise SystemExit(subprocess.run(command).returncode)
