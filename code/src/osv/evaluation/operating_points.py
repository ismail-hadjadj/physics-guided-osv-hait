"""
Fixed security operating points estimation (FAR @ target FRR).
"""

from typing import Tuple
import numpy as np


def interpolate_far_at_frr(
    frr_array: np.ndarray,
    far_array: np.ndarray,
    thresholds: np.ndarray,
    target_frr: float
) -> Tuple[float, float]:
    """
    Estimates FAR and decision threshold at exactly target_frr (e.g. 0.01 or 0.05).
    Uses monotonic sweep bracketing and linear interpolation.
    """
    frr_arr = np.asarray(frr_array, dtype=np.float64)
    far_arr = np.asarray(far_array, dtype=np.float64)
    thresh_arr = np.asarray(thresholds, dtype=np.float64)
    
    if len(frr_arr) == 0:
        raise ValueError("Arrays cannot be empty.")
    if not (len(frr_arr) == len(far_arr) == len(thresh_arr)):
        raise ValueError("Array length mismatch.")
        
    sort_idx = np.argsort(thresh_arr)
    thresh_arr = thresh_arr[sort_idx]
    frr_arr = frr_arr[sort_idx]
    far_arr = far_arr[sort_idx]
    
    if target_frr >= np.max(frr_arr):
        return float(far_arr[0]), float(thresh_arr[0])
    if target_frr <= np.min(frr_arr):
        return float(far_arr[-1]), float(thresh_arr[-1])
        
    exact = np.where(np.isclose(frr_arr, target_frr, atol=1e-9))[0]
    if len(exact) > 0:
        return float(np.mean(far_arr[exact])), float(np.mean(thresh_arr[exact]))
        
    idx_ge = np.where(frr_arr >= target_frr)[0]
    i = int(idx_ge[-1])
    
    frr1, frr2 = frr_arr[i], frr_arr[i + 1]
    far1, far2 = far_arr[i], far_arr[i + 1]
    t1, t2 = thresh_arr[i], thresh_arr[i + 1]
    
    denom = frr1 - frr2
    w = 0.5 if abs(denom) < 1e-12 else (frr1 - target_frr) / denom
    w = max(0.0, min(1.0, float(w)))
    
    far_interp = float(far1 + w * (far2 - far1))
    t_interp = float(t1 + w * (t2 - t1))
    return far_interp, t_interp
