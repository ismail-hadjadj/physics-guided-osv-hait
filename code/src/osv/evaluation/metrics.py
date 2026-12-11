"""
Exact biometric metric calculation and linear interpolation of Equal Error Rate (EER).
"""

from typing import Tuple
import numpy as np


def interpolate_eer(
    far_array: np.ndarray,
    frr_array: np.ndarray,
    thresholds: np.ndarray
) -> Tuple[float, float]:
    """
    Computes EER and optimal threshold via linear interpolation
    between adjacent threshold points where FAR and FRR curves intersect.
    
    Returns:
        (eer_score, optimal_threshold)
    """
    far_arr = np.asarray(far_array, dtype=np.float64)
    frr_arr = np.asarray(frr_array, dtype=np.float64)
    thresh_arr = np.asarray(thresholds, dtype=np.float64)
    
    diff = far_arr - frr_arr
    sign_changes = np.where(np.diff(np.sign(diff)))[0]
    
    if len(sign_changes) == 0:
        idx = int(np.argmin(np.abs(diff)))
        return float((far_arr[idx] + frr_arr[idx]) / 2.0), float(thresh_arr[idx])
        
    idx = int(sign_changes[0])
    t1, t2 = thresh_arr[idx], thresh_arr[idx + 1]
    far1, far2 = far_arr[idx], far_arr[idx + 1]
    frr1, frr2 = frr_arr[idx], frr_arr[idx + 1]
    d1, d2 = diff[idx], diff[idx + 1]
    
    denom = d1 - d2
    w = 0.5 if abs(denom) < 1e-12 else d1 / denom
    w = max(0.0, min(1.0, float(w)))
    
    opt_threshold = float(t1 + w * (t2 - t1))
    eer_far = far1 + w * (far2 - far1)
    eer_frr = frr1 + w * (frr2 - frr1)
    eer = float((eer_far + eer_frr) / 2.0)
    return eer, opt_threshold
