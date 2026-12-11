"""
ROC curve calculation and trapezoidal Area Under the Curve (AUC) integration.
"""

import numpy as np


def compute_roc_auc(far_array: np.ndarray, frr_array: np.ndarray) -> float:
    """
    Computes Area Under ROC Curve (AUC) using trapezoidal integration of TPR vs FAR.
    """
    tpr = 1.0 - np.asarray(frr_array, dtype=np.float64)
    far = np.asarray(far_array, dtype=np.float64)
    
    sort_idx = np.argsort(far)
    far_sorted = far[sort_idx]
    tpr_sorted = tpr[sort_idx]
    
    far_pts = np.concatenate(([0.0], far_sorted, [1.0]))
    tpr_pts = np.concatenate(([0.0], tpr_sorted, [1.0]))
    
    auc = float(np.trapz(tpr_pts, far_pts))
    return max(0.0, min(1.0, auc))
