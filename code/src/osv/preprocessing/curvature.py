"""
Continuous parametric curvature calculation along ordered skeleton segments.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def compute_parametric_curvature(
    coords: np.ndarray,
    sigma: float = 2.0,
    epsilon: float = 1e-6
) -> np.ndarray:
    """
    Computes continuous parametric trajectory curvature kappa(s) along ordered coordinates:
    
        kappa(s) = |x'(s)*y''(s) - y'(s)*x''(s)| / (x'(s)^2 + y'(s)^2 + epsilon)^(3/2)
        
    Args:
        coords: (N, 2) array of ordered coordinates (x, y).
        sigma: Standard deviation for 1D Gaussian derivative filter.
        epsilon: Regularization constant preventing division by zero.
        
    Returns:
        kappa: (N,) array of non-negative finite curvature values.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must be (N, 2) array")
    if coords.shape[0] < 3:
        return np.zeros(coords.shape[0], dtype=np.float64)
        
    x = coords[:, 0]
    y = coords[:, 1]
    
    # 1D Gaussian derivatives along the continuous parameter curve
    dx = gaussian_filter1d(x, sigma=sigma, order=1, mode="nearest")
    dy = gaussian_filter1d(y, sigma=sigma, order=1, mode="nearest")
    ddx = gaussian_filter1d(x, sigma=sigma, order=2, mode="nearest")
    ddy = gaussian_filter1d(y, sigma=sigma, order=2, mode="nearest")
    
    numerator = np.abs(dx * ddy - dy * ddx)
    speed_sq = dx**2 + dy**2 + epsilon
    denominator = speed_sq ** 1.5
    
    kappa = numerator / denominator
    
    # Ensure zero NaN/Inf and non-negative
    kappa = np.nan_to_num(kappa, nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(0.0, kappa)
