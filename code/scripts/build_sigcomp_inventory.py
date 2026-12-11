#!/usr/bin/env python3
"""
build_sigcomp_inventory.py - Deterministic Canonical Inventory Generator

Generates verified canonical inventories for ICDAR 2011 (SigComp2011) Dutch and Chinese
offline signature benchmarks based strictly on the documented competition filename grammar.
Also supports generating dataset inventory manifests for publication tracking.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PARSER_VERSION = "1.0.0"
SCHEMA_VERSION = "canonical-inventory-v1"

# Documented SigComp2011 Offline Filename Grammar Rules
RULES = {
    "RULE-TR-GEN": {
        "pattern": re.compile(r"^(\d{3})_(\d{1,2})\.(png|PNG)$"),
        "role": "train_genuine",
        "is_genuine": True,
        "is_skilled": False,
        "partition": "train",
    },
    "RULE-TR-FORG": {
        "pattern": re.compile(r"^(\d{4})(\d{3})_(\d{1,2})\.(png|PNG)$"),
        "role": "train_skilled_forgery",
        "is_genuine": False,
        "is_skilled": True,
        "partition": "train",
    },
    "RULE-TE-REF": {
        "pattern": re.compile(r"^(\d{1,2})_(\d{3})\.(png|PNG)$"),
        "role": "test_reference",
        "is_genuine": True,
        "is_skilled": False,
        "partition": "test",
    },
    "RULE-TE-QGEN": {
        "pattern": re.compile(r"^(\d{1,2})_(\d{3})\.(png|PNG)$"),
        "role": "test_questioned_genuine",
        "is_genuine": True,
        "is_skilled": False,
        "partition": "test",
    },
    "RULE-TE-QFORG": {
        "pattern": re.compile(r"^(\d{1,2})_(\d{4})(\d{3})\.(png|PNG)$"),
        "role": "test_questioned_skilled_forgery",
        "is_genuine": False,
        "is_skilled": True,
        "partition": "test",
    },
}


def compute_file_sha256(filepath: Path) -> str:
    """Computes SHA-256 digest of a local file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def parse_sigcomp_filename(
    filename: str,
    context: str,
    directory_writer_id: Optional[str] = None
) -> Tuple[Dict[str, Any], str]:
    """
    Parses a SigComp filename according to documented grammar rules.
    Fails closed if the filename does not match, matches ambiguously, or mismatches the directory writer ID.
    """
    matches = []

    if context == "train_genuine":
        m = RULES["RULE-TR-GEN"]["pattern"].match(filename)
        if m:
            writer_id, sample_idx = m.group(1), int(m.group(2))
            matches.append((
                "RULE-TR-GEN",
                writer_id,
                sample_idx,
                writer_id,
                None,
                RULES["RULE-TR-GEN"]
            ))
    elif context == "train_forged":
        m = RULES["RULE-TR-FORG"]["pattern"].match(filename)
        if m:
            forger_id, target_writer_id, sample_idx = m.group(1), m.group(2), int(m.group(3))
            matches.append((
                "RULE-TR-FORG",
                target_writer_id,
                sample_idx,
                target_writer_id,
                forger_id,
                RULES["RULE-TR-FORG"]
            ))
    elif context == "test_ref":
        m = RULES["RULE-TE-REF"]["pattern"].match(filename)
        if m:
            sample_idx, writer_id = int(m.group(1)), m.group(2)
            matches.append((
                "RULE-TE-REF",
                writer_id,
                sample_idx,
                writer_id,
                None,
                RULES["RULE-TE-REF"]
            ))
    elif context == "test_questioned":
        m_qforg = RULES["RULE-TE-QFORG"]["pattern"].match(filename)
        m_qgen = RULES["RULE-TE-QGEN"]["pattern"].match(filename)
        if m_qforg:
            sample_idx, forger_id, target_writer_id = int(m_qforg.group(1)), m_qforg.group(2), m_qforg.group(3)
            matches.append((
                "RULE-TE-QFORG",
                target_writer_id,
                sample_idx,
                target_writer_id,
                forger_id,
                RULES["RULE-TE-QFORG"]
            ))
        elif m_qgen:
            sample_idx, writer_id = int(m_qgen.group(1)), m_qgen.group(2)
            matches.append((
                "RULE-TE-QGEN",
                writer_id,
                sample_idx,
                writer_id,
                None,
                RULES["RULE-TE-QGEN"]
            ))
    else:
        raise ValueError(f"Unknown parsing context: {context}")

    if len(matches) == 0:
        raise ValueError(f"SigComp syntax error: Unparsed filename '{filename}' in context '{context}'")
    if len(matches) > 1:
        raise ValueError(f"SigComp syntax error: Ambiguous multi-match for '{filename}' in context '{context}'")

    rule_id, writer_id, sample_idx, target_writer_id, forger_id, rule_meta = matches[0]

    if directory_writer_id is not None and writer_id != directory_writer_id:
        raise ValueError(
            f"Writer ID mismatch: Encoded writer '{writer_id}' does not match "
            f"directory writer '{directory_writer_id}' for file '{filename}'"
        )

    parsed_info = {
        "writer_id": writer_id,
        "sample_role": rule_meta["role"],
        "sample_index": sample_idx,
        "is_genuine": rule_meta["is_genuine"],
        "is_skilled_forgery": rule_meta["is_skilled"],
        "kind": "genuine" if rule_meta["is_genuine"] else "skilled",
        "target_writer_id": target_writer_id,
        "forger_id": forger_id,
        "partition": rule_meta["partition"],
        "source_filename": filename,
        "parser_rule_id": rule_id,
        "parser_version": PARSER_VERSION,
    }
    return parsed_info, rule_id


def build_sigcomp_dataset_inventory(
    raw_root: Path,
    script: str
) -> Dict[str, Any]:
    """
    Scans the raw SigComp repository partition, verifies every filename against grammar,
    computes SHA-256 hashes, and produces deterministic inventory records.
    """
    script_normalized = "Dutch" if script.lower() == "dutch" else "Chinese"
    ref_dir_name = "Reference(646)" if script_normalized == "Dutch" else "Ref(115)"
    q_dir_name = "Questioned(1287)" if script_normalized == "Dutch" else "Questioned(487)"

    train_base = raw_root / "train" / "OfflineSignatures" / script_normalized / "TrainingSet"
    test_base = raw_root / "test" / "OfflineSignatures" / script_normalized

    if not train_base.exists():
        raise FileNotFoundError(f"TrainingSet directory not found at: {train_base}")
    if not test_base.exists():
        raise FileNotFoundError(f"Test directory not found at: {test_base}")

    records: List[Dict[str, Any]] = []

    # 1. Parse TrainingSet Genuine
    train_gen_dir = train_base / "Offline Genuine"
    if not train_gen_dir.exists():
        raise FileNotFoundError(f"Training genuine dir not found: {train_gen_dir}")
    for file_path in sorted(train_gen_dir.glob("*.*")):
        if file_path.suffix.lower() not in [".png"]:
            continue
        parsed, _ = parse_sigcomp_filename(file_path.name, context="train_genuine")
        rel_path = f"TrainingSet/Offline Genuine/{file_path.name}"
        records.append({
            "path": rel_path,
            "relative_path": rel_path,
            "sha256": compute_file_sha256(file_path),
            "file_size": file_path.stat().st_size,
            "modality": "offline",
            "script": script_normalized,
            **parsed
        })

    # 2. Parse TrainingSet Forged
    train_forg_dir = train_base / "Offline Forgeries"
    if not train_forg_dir.exists():
        raise FileNotFoundError(f"Training forgery dir not found: {train_forg_dir}")
    for file_path in sorted(train_forg_dir.glob("*.*")):
        if file_path.suffix.lower() not in [".png"]:
            continue
        parsed, _ = parse_sigcomp_filename(file_path.name, context="train_forged")
        rel_path = f"TrainingSet/Offline Forgeries/{file_path.name}"
        records.append({
            "path": rel_path,
            "relative_path": rel_path,
            "sha256": compute_file_sha256(file_path),
            "file_size": file_path.stat().st_size,
            "modality": "offline",
            "script": script_normalized,
            **parsed
        })

    # 3. Parse Test Reference
    test_ref_dir = test_base / ref_dir_name
    if not test_ref_dir.exists():
        raise FileNotFoundError(f"Test reference dir not found: {test_ref_dir}")
    for writer_dir in sorted(test_ref_dir.iterdir()):
        if not writer_dir.is_dir():
            continue
        w_dir_id = writer_dir.name
        for file_path in sorted(writer_dir.glob("*.*")):
            if file_path.suffix.lower() not in [".png"]:
                continue
            parsed, _ = parse_sigcomp_filename(
                file_path.name, context="test_ref", directory_writer_id=w_dir_id
            )
            rel_path = f"{ref_dir_name}/{w_dir_id}/{file_path.name}"
            records.append({
                "path": rel_path,
                "relative_path": rel_path,
                "sha256": compute_file_sha256(file_path),
                "file_size": file_path.stat().st_size,
                "modality": "offline",
                "script": script_normalized,
                **parsed
            })

    # 4. Parse Test Questioned
    test_q_dir = test_base / q_dir_name
    if not test_q_dir.exists():
        raise FileNotFoundError(f"Test questioned dir not found: {test_q_dir}")
    for writer_dir in sorted(test_q_dir.iterdir()):
        if not writer_dir.is_dir():
            continue
        w_dir_id = writer_dir.name
        for file_path in sorted(writer_dir.glob("*.*")):
            if file_path.suffix.lower() not in [".png"]:
                continue
            parsed, _ = parse_sigcomp_filename(
                file_path.name, context="test_questioned", directory_writer_id=w_dir_id
            )
            rel_path = f"{q_dir_name}/{w_dir_id}/{file_path.name}"
            records.append({
                "path": rel_path,
                "relative_path": rel_path,
                "sha256": compute_file_sha256(file_path),
                "file_size": file_path.stat().st_size,
                "modality": "offline",
                "script": script_normalized,
                **parsed
            })

    # Sort records deterministically by (partition, writer_id, kind, relative_path)
    records.sort(key=lambda r: (r["partition"], r["writer_id"], r["kind"], r["relative_path"]))

    unique_writers = sorted(list(set(r["writer_id"] for r in records)))
    dev_writers = sorted(list(set(r["writer_id"] for r in records if r["partition"] == "train")))
    test_writers = sorted(list(set(r["writer_id"] for r in records if r["partition"] == "test")))

    # Calculate overall inventory hash over deterministic payload
    canonical_json_bytes = json.dumps(records, sort_keys=True, indent=2).encode("utf-8")
    inventory_sha256 = hashlib.sha256(canonical_json_bytes).hexdigest()

    dataset_manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": f"SigComp2011_{script_normalized}",
        "script": script_normalized,
        "source_release": "ICDAR2011 SigComp Official Offline Distribution",
        "source_root": str(raw_root),
        "parser_version": PARSER_VERSION,
        "creation_timestamp": "2026-09-13T18:00:00Z",
        "record_count": len(records),
        "writer_count": len(unique_writers),
        "partition_counts": {
            "train_writers": len(dev_writers),
            "test_writers": len(test_writers),
            "train_genuine": sum(1 for r in records if r["sample_role"] == "train_genuine"),
            "train_skilled_forgery": sum(1 for r in records if r["sample_role"] == "train_skilled_forgery"),
            "test_reference": sum(1 for r in records if r["sample_role"] == "test_reference"),
            "test_questioned_genuine": sum(1 for r in records if r["sample_role"] == "test_questioned_genuine"),
            "test_questioned_skilled_forgery": sum(1 for r in records if r["sample_role"] == "test_questioned_skilled_forgery"),
        },
        "inventory_sha256": inventory_sha256,
        "samples": records
    }
    return dataset_manifest


def build_cedar_dataset_inventory(cedar_root: Path) -> Dict[str, Any]:
    """Generates dataset inventory for CEDAR offline benchmark."""
    org_dir = cedar_root / "full_org"
    forg_dir = cedar_root / "full_forg"

    if not org_dir.exists() or not forg_dir.exists():
        raise FileNotFoundError(f"CEDAR directories missing under: {cedar_root}")

    records = []
    # Genuine
    for p in sorted(org_dir.glob("original_*_*.png")):
        parts = p.stem.split("_")
        writer_id = parts[1]
        sample_idx = int(parts[2])
        rel_path = f"full_org/{p.name}"
        records.append({
            "path": rel_path,
            "relative_path": rel_path,
            "sha256": compute_file_sha256(p),
            "file_size": p.stat().st_size,
            "modality": "offline",
            "script": "Latin",
            "writer_id": writer_id,
            "sample_role": "benchmark_genuine",
            "sample_index": sample_idx,
            "is_genuine": True,
            "is_skilled_forgery": False,
            "kind": "genuine",
            "target_writer_id": writer_id,
            "forger_id": None,
            "source_filename": p.name,
            "parser_rule_id": "RULE-CEDAR-ORG",
            "parser_version": PARSER_VERSION,
        })

    # Forgeries
    for p in sorted(forg_dir.glob("forgeries_*_*.png")):
        parts = p.stem.split("_")
        writer_id = parts[1]
        sample_idx = int(parts[2])
        rel_path = f"full_forg/{p.name}"
        records.append({
            "path": rel_path,
            "relative_path": rel_path,
            "sha256": compute_file_sha256(p),
            "file_size": p.stat().st_size,
            "modality": "offline",
            "script": "Latin",
            "writer_id": writer_id,
            "sample_role": "benchmark_skilled_forgery",
            "sample_index": sample_idx,
            "is_genuine": False,
            "is_skilled_forgery": True,
            "kind": "skilled",
            "target_writer_id": writer_id,
            "forger_id": "skilled_forger",
            "source_filename": p.name,
            "parser_rule_id": "RULE-CEDAR-FORG",
            "parser_version": PARSER_VERSION,
        })

    records.sort(key=lambda r: (int(r["writer_id"]), r["kind"], r["relative_path"]))
    unique_writers = sorted(list(set(r["writer_id"] for r in records)), key=int)

    canonical_json_bytes = json.dumps(records, sort_keys=True, indent=2).encode("utf-8")
    inventory_sha256 = hashlib.sha256(canonical_json_bytes).hexdigest()

    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "CEDAR",
        "script": "Latin",
        "source_release": "CEDAR Offline Signature Dataset (Center of Excellence for Document Analysis and Recognition)",
        "source_root": str(cedar_root),
        "parser_version": PARSER_VERSION,
        "creation_timestamp": "2026-09-13T18:00:00Z",
        "record_count": len(records),
        "writer_count": len(unique_writers),
        "partition_counts": {
            "total_writers": len(unique_writers),
            "genuine_signatures": sum(1 for r in records if r["is_genuine"]),
            "skilled_forgeries": sum(1 for r in records if r["is_skilled_forgery"]),
        },
        "inventory_sha256": inventory_sha256,
        "samples": records
    }


def main():
    parser = argparse.ArgumentParser(description="Generate deterministic SigComp2011 and CEDAR canonical inventories.")
    parser.add_argument("--raw-root", type=str, default=r"F:\artDL\data\ICDAR2011", help="Raw ICDAR 2011 root")
    parser.add_argument("--script", type=str, choices=["dutch", "chinese", "cedar"], default="dutch", help="Script or dataset")
    parser.add_argument("--cedar-root", type=str, default=r"F:\artDL\data\CEDAR", help="Raw CEDAR root")
    parser.add_argument("--output", type=str, required=True, help="Destination canonical inventory JSON path")
    parser.add_argument("--manifest-output", type=str, default=None, help="Optional dataset inventory manifest output")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.script == "cedar":
        print(f"[+] Indexing CEDAR dataset from: {args.cedar_root}")
        manifest = build_cedar_dataset_inventory(Path(args.cedar_root))
    else:
        print(f"[+] Indexing SigComp2011 {args.script.upper()} dataset from: {args.raw_root}")
        manifest = build_sigcomp_dataset_inventory(Path(args.raw_root), args.script)

    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[+] Successfully wrote {manifest['record_count']} records to: {out_path}")
    print(f"[+] Inventory SHA-256: {manifest['inventory_sha256']}")

    if args.manifest_output:
        m_out = Path(args.manifest_output)
        m_out.parent.mkdir(parents=True, exist_ok=True)
        m_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[+] Exported dataset inventory manifest to: {m_out}")


if __name__ == "__main__":
    main()
