#!/usr/bin/env python3
"""
scripts/generate_hard_negatives.py - Standalone synthesis CLI.
"""

import argparse
import json
import os
import sys
import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from osv.synthesis.hard_negative_generator import HardNegativeGenerator


def main():
    parser = argparse.ArgumentParser(description="Generate rank-filtered synthetic hard negatives")
    parser.add_argument("--config", type=str, default="configs/cedar.yaml")
    parser.add_argument("--output_dir", type=str, default="results/hard_negatives")
    parser.add_argument("--num_candidates", type=int, default=4)
    args = parser.parse_args()
    
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
        
    os.makedirs(args.output_dir, exist_ok=True)
    gen = HardNegativeGenerator(cfg)
    
    # Generate mock signature for testing CLI
    canvas = np.zeros((224, 224), dtype=np.uint8)
    cv2.putText(canvas, "Signature", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 3)
    
    candidates = gen.generate_candidates_for_image(canvas, num_candidates=args.num_candidates)
    manifest = []
    for c in candidates:
        fname = f"cand_{c['candidate_index']}_rank_{c['rank']}_sel_{c['selected']}.png"
        fpath = os.path.join(args.output_dir, fname)
        cv2.imwrite(fpath, c["image"])
        manifest.append({
            "file": fname,
            "rank": c["rank"],
            "selected": c["selected"],
            "s_diff": c["s_diff"],
            "components": c["components"]
        })
        
    with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Generated {len(candidates)} candidates. Selected: {sum(c['selected'] for c in candidates)}. Manifest saved.")

if __name__ == "__main__":
    main()
