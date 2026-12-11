"""
Unified biometric evaluator implementing strict zero-fabrication and complete metric disambiguation.
"""

from typing import List, Dict, Any, Optional
import os
import numpy as np
import torch

from osv.evaluation.metrics import interpolate_eer
from osv.evaluation.roc import compute_roc_auc
from osv.evaluation.operating_points import interpolate_far_at_frr


def evaluate_biometric_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    pair_types: List[str],
    num_thresholds: int = 2000,
    threshold_padding: float = 0.05,
) -> Dict[str, Any]:
    """
    Computes complete biometric evaluation suite:
        - Skilled EER & AUC
        - Random EER & AUC
        - Combined EER & AUC
        - FAR @ FRR=1% & FAR @ FRR=5%
        - Optimal decision thresholds
    """
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    pair_types = np.asarray(pair_types)
    if not (len(labels) == len(scores) == len(pair_types)):
        raise ValueError("labels, scores, and pair_types must have equal lengths")
    if not np.all(np.isin(labels, [0.0, 1.0])):
        raise ValueError("Labels must use the canonical genuine=1, negative=0 definition")
    allowed_pair_types = {"positive", "skilled", "skilled_forgery", "random", "random_negative"}
    unknown_pair_types = sorted(set(map(str, pair_types)) - allowed_pair_types)
    if unknown_pair_types:
        raise ValueError(f"Unknown or non-evaluation pair types: {unknown_pair_types}")
    
    pos_mask = (labels == 1.0)
    skilled_mask = (pair_types == "skilled_forgery") | (pair_types == "skilled")
    random_mask = (pair_types == "random_negative") | (pair_types == "random")
    all_neg_mask = (labels == 0.0)
    
    n_pos = int(np.sum(pos_mask))
    n_skilled = int(np.sum(skilled_mask))
    n_random = int(np.sum(random_mask))
    n_all_neg = int(np.sum(all_neg_mask))
    
    if n_pos == 0 or n_all_neg == 0:
        raise ValueError(f"Requires positive and negative pairs. (Pos: {n_pos}, Neg: {n_all_neg})")
        
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    thresholds = np.linspace(max(0.0, s_min - threshold_padding), s_max + threshold_padding, num_thresholds)
    
    frr_list = []
    far_sk_list = []
    far_rd_list = []
    far_glob_list = []
    
    for tau in thresholds:
        pred_pos = (scores < tau)
        frr = np.sum((~pred_pos) & pos_mask) / n_pos
        far_sk = (np.sum(pred_pos & skilled_mask) / n_skilled) if n_skilled > 0 else 0.0
        far_rd = (np.sum(pred_pos & random_mask) / n_random) if n_random > 0 else 0.0
        far_glob = np.sum(pred_pos & all_neg_mask) / n_all_neg
        
        frr_list.append(frr)
        far_sk_list.append(far_sk)
        far_rd_list.append(far_rd)
        far_glob_list.append(far_glob)
        
    frr_arr = np.array(frr_list, dtype=np.float64)
    far_sk_arr = np.array(far_sk_list, dtype=np.float64)
    far_rd_arr = np.array(far_rd_list, dtype=np.float64)
    far_glob_arr = np.array(far_glob_list, dtype=np.float64)
    
    # 1. EER
    eer_sk, tau_sk = interpolate_eer(far_sk_arr, frr_arr, thresholds) if n_skilled > 0 else (0.0, 0.0)
    eer_rd, tau_rd = interpolate_eer(far_rd_arr, frr_arr, thresholds) if n_random > 0 else (0.0, 0.0)
    eer_glob, tau_glob = interpolate_eer(far_glob_arr, frr_arr, thresholds)
    
    # 2. AUC
    auc_sk = compute_roc_auc(far_sk_arr, frr_arr) if n_skilled > 0 else 0.0
    auc_rd = compute_roc_auc(far_rd_arr, frr_arr) if n_random > 0 else 0.0
    auc_glob = compute_roc_auc(far_glob_arr, frr_arr)
    
    # 3. Security Operating Points
    far_at_frr1, tau_at_frr1 = interpolate_far_at_frr(frr_arr, far_glob_arr, thresholds, target_frr=0.01)
    far_at_frr5, tau_at_frr5 = interpolate_far_at_frr(frr_arr, far_glob_arr, thresholds, target_frr=0.05)
    
    return {
        "skilled": {
            "EER": eer_sk,
            "threshold": tau_sk,
            "AUC": auc_sk
        },
        "random": {
            "EER": eer_rd,
            "threshold": tau_rd,
            "AUC": auc_rd
        },
        "global": {
            "EER": eer_glob,
            "threshold": tau_glob,
            "AUC": auc_glob,
            "FAR_at_FRR1": far_at_frr1,
            "threshold_at_FRR1": tau_at_frr1,
            "FAR_at_FRR5": far_at_frr5,
            "threshold_at_FRR5": tau_at_frr5
        },
        "thresholds": thresholds.tolist(),
        "frr": frr_arr.tolist(),
        "far_skilled": far_sk_arr.tolist(),
        "far_random": far_rd_arr.tolist(),
        "far_global": far_glob_arr.tolist()
    }


def verify_checkpoint_presence(checkpoint_path: str):
    """Strict anti-fabrication runtime rule."""
    import os
    if not os.path.exists(checkpoint_path):
        raise RuntimeError(
            f"ANTI-FABRICATION RULE: Checkpoint file '{checkpoint_path}' does not exist! "
            "Evaluation cannot proceed with artificial or simulated distributions."
        )


RAW_SCORE_FIELDS = ("distance", "label", "pair_type", "pair_id", "writer_id")


def save_raw_scores(path: str, distances: np.ndarray, labels: np.ndarray,
                    pair_types: List[str], pair_ids: List[str], writer_ids: List[str]) -> None:
    arrays = {
        "distance": np.asarray(distances, dtype=np.float64),
        "label": np.asarray(labels, dtype=np.float64),
        "pair_type": np.asarray(pair_types, dtype=str),
        "pair_id": np.asarray(pair_ids, dtype=str),
        "writer_id": np.asarray(writer_ids, dtype=str),
    }
    lengths = {len(value) for value in arrays.values()}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise ValueError("Raw score fields must be non-empty and have equal lengths")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_raw_scores(path: str) -> Dict[str, np.ndarray]:
    if not os.path.exists(path):
        raise RuntimeError(f"Raw score file does not exist: {path}")
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(set(RAW_SCORE_FIELDS) - set(archive.files))
        if missing:
            raise RuntimeError(f"Raw score file is missing fields: {missing}")
        output = {key: archive[key] for key in RAW_SCORE_FIELDS}
    if len({len(value) for value in output.values()}) != 1:
        raise RuntimeError("Raw score fields have inconsistent lengths")
    return output


def evaluate_raw_score_file(path: str, num_thresholds: int = 2000,
                            threshold_padding: float = 0.05) -> Dict[str, Any]:
    raw = load_raw_scores(path)
    return evaluate_biometric_metrics(raw["label"], raw["distance"], raw["pair_type"],
                                      num_thresholds, threshold_padding)
