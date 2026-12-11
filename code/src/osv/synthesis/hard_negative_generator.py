"""
Rank-based synthetic hard-negative candidate generator and manifest builder.
"""

import os
import json
from typing import List, Dict, Any
import cv2
import numpy as np

from osv.preprocessing.skeleton import binarize_signature, extract_skeleton
from osv.preprocessing.paths import trace_ordered_segments
from osv.preprocessing.hesitation import render_perturbed_signature
from osv.synthesis.structural_discrepancy import compute_structural_discrepancy


class HardNegativeGenerator:
    """
    Generates and rank-filters synthetic hard negatives based on S_diff.
    """
    def __init__(self, config: Dict[str, Any]):
        self.kinematics = config.get("kinematics", config.get("synthesis", {}))
        self.synthesis = config.get("s_diff", config.get("synthesis", {}))
        definition = self.synthesis.get("definition", "beta_ssim*(1-SSIM)+beta_grad*D_grad")
        if definition != "beta_ssim*(1-SSIM)+beta_grad*D_grad":
            raise ValueError("Only the canonical two-component S_diff is supported")
        self.beta_ssim = float(self.synthesis.get("beta_ssim", 0.50))
        self.beta_grad = float(self.synthesis.get("beta_grad", 0.50))
        self.ranking_fraction = float(self.synthesis.get("ranking_fraction", 0.25))
        self.epsilon = float(self.synthesis.get("gradient_epsilon", self.synthesis.get("epsilon", 1e-5)))
        self.sobel_ksize = int(self.synthesis.get("sobel_ksize", 3))
        self.candidate_count = int(self.kinematics.get("candidate_count", 4))
        self.min_segment_length = int(self.kinematics.get("min_segment_length", 5))
        self.seed_stride = int(self.kinematics.get("candidate_seed_stride", 101))
        self.selection_strategy = self.synthesis.get("selection_strategy", "rank_ascending")
        self.tie_breaker = self.synthesis.get("tie_breaker", "candidate_index_ascending")
        if self.selection_strategy not in {"rank_ascending", "first_candidate"} or self.tie_breaker != "candidate_index_ascending":
            raise ValueError("Unsupported hard-negative ranking policy")
        
    def generate_candidates_for_image(
        self,
        genuine_img: np.ndarray,
        num_candidates: int = None,
        base_seed: int = 42
    ) -> List[Dict[str, Any]]:
        """
        Generates K candidates and ranks them by S_diff.
        """
        bin_img = binarize_signature(genuine_img)
        skel = extract_skeleton(bin_img)
        segments = trace_ordered_segments(skel, min_segment_length=self.min_segment_length)
        
        num_candidates = self.candidate_count if num_candidates is None else int(num_candidates)
        candidates = []
        for c_idx in range(num_candidates):
            seed = base_seed + c_idx * self.seed_stride
            rendered = render_perturbed_signature(
                segments, bin_img.shape, self.kinematics, seed=seed
            )
            s_diff, comps = compute_structural_discrepancy(
                bin_img * 255, rendered,
                beta_ssim=self.beta_ssim,
                beta_grad=self.beta_grad,
                epsilon=self.epsilon,
                sobel_ksize=self.sobel_ksize,
            )
            candidates.append({
                "candidate_index": c_idx,
                "image": rendered,
                "s_diff": s_diff,
                "components": comps,
                "seed": seed
            })
            
        # Rank by S_diff in ascending order (closest structural fidelity to genuine)
        candidates.sort(key=lambda x: (x["s_diff"], x["candidate_index"]))
        for rank, c in enumerate(candidates, start=1):
            c["rank"] = rank
            
        if self.selection_strategy == "first_candidate":
            for candidate in candidates:
                candidate["selected"] = candidate["candidate_index"] == 0
        else:
            n_select = max(1, int(round(num_candidates * self.ranking_fraction)))
            for i, c in enumerate(candidates):
                c["selected"] = i < n_select
            
        return candidates
