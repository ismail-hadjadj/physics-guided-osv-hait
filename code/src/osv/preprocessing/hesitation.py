"""
Curvature-conditioned stochastic spatial hesitation perturbation synthesis.
"""

from typing import List, Tuple, Dict, Any
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from osv.preprocessing.curvature import compute_parametric_curvature


def synthesize_hesitation_perturbation(
    coords: np.ndarray,
    sigma_0: float = 0.60,
    gamma: float = 2.50,
    alpha: float = 1.50,
    rho: float = 0.50,
    seed: int = None,
    curvature_sigma: float = 2.0,
    curvature_epsilon: float = 1e-6,
    curvature_normalization: str = "segment_max",
    derivative_method: str = "gaussian",
    tangent_sigma: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies curvature-conditioned spatial stochastic hesitation displacements:
        sigma_h(s) = sigma_0 * (1 + gamma * kappa_norm(s)^alpha)
        delta_n ~ N(0, sigma_h^2)
        delta_t ~ N(0, (rho * sigma_h)^2)
        r_pert = r + delta_n * u_n + delta_t * u_t
    """
    rng = np.random.default_rng(seed)
    N = coords.shape[0]
    if N < 3:
        return coords.copy(), np.zeros(N)
        
    if derivative_method != "gaussian":
        raise ValueError(f"Unsupported derivative_method: {derivative_method}")
    if curvature_normalization != "segment_max":
        raise ValueError(f"Unsupported curvature_normalization: {curvature_normalization}")
    kappa = compute_parametric_curvature(coords, sigma=curvature_sigma, epsilon=curvature_epsilon)
    k_max = np.max(kappa)
    k_norm = kappa / (k_max + curvature_epsilon) if k_max > 0 else kappa
    
    sigma_h = sigma_0 * (1.0 + gamma * (k_norm ** alpha))
    
    # Tangent and Normal unit vectors
    dx = gaussian_filter1d(coords[:, 0], sigma=tangent_sigma, order=1, mode="nearest")
    dy = gaussian_filter1d(coords[:, 1], sigma=tangent_sigma, order=1, mode="nearest")
    speed = np.sqrt(dx**2 + dy**2) + curvature_epsilon
    
    u_t = np.stack([dx / speed, dy / speed], axis=-1)
    u_n = np.stack([-dy / speed, dx / speed], axis=-1)
    
    delta_n = rng.normal(0.0, sigma_h, size=N)
    delta_t = rng.normal(0.0, rho * sigma_h, size=N)
    
    pert_coords = coords + delta_n[:, None] * u_n + delta_t[:, None] * u_t
    return pert_coords, kappa


def render_perturbed_signature(
    segments: List[np.ndarray],
    image_shape: Tuple[int, int],
    kinematics: Dict[str, Any],
    seed: int = None
) -> np.ndarray:
    """
    Renders spatial hesitation perturbations and local dwell points into an image.
    """
    rng = np.random.default_rng(seed)
    canvas = np.zeros(image_shape, dtype=np.uint8)
    
    sigma_0 = kinematics.get("sigma_0", 0.60)
    gamma = kinematics.get("gamma", 2.50)
    alpha = kinematics.get("alpha", 1.50)
    rho = kinematics.get("rho", 0.50)
    dwell_prob = kinematics.get("dwell_probability", 0.20)
    r_min = kinematics.get("dwell_radius_min", 2)
    r_max = kinematics.get("dwell_radius_max", 3)
    k_dwell = kinematics.get("dwell_curvature_threshold", 0.60)
    k_thick = kinematics.get("thickening_curvature_threshold", 0.40)
    base_stroke_width = int(kinematics.get("base_stroke_width", 1))
    thick_stroke_width = int(kinematics.get("thick_stroke_width", 2))
    curvature_sigma = kinematics.get("curvature_sigma", 2.0)
    curvature_epsilon = kinematics.get("curvature_epsilon", 1e-6)
    curvature_normalization = kinematics.get("curvature_normalization", "segment_max")
    derivative_method = kinematics.get("derivative_method", "gaussian")
    tangent_sigma = kinematics.get("tangent_sigma", 1.5)
    
    for seg in segments:
        if len(seg) < 3:
            continue
        p_seg, kappa = synthesize_hesitation_perturbation(
            seg, sigma_0, gamma, alpha, rho,
            seed=rng.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32),
            curvature_sigma=curvature_sigma, curvature_epsilon=curvature_epsilon,
            curvature_normalization=curvature_normalization, derivative_method=derivative_method,
            tangent_sigma=tangent_sigma,
        )
        k_max = np.max(kappa)
        k_norm = kappa / (k_max + curvature_epsilon) if k_max > 0 else np.zeros_like(kappa)
        
        # Render stroke line segments
        pts = np.round(p_seg).astype(np.int32)
        for i in range(len(pts) - 1):
            pt1 = tuple(pts[i])
            pt2 = tuple(pts[i + 1])
            thick = thick_stroke_width if k_norm[i] > k_thick else base_stroke_width
            cv2.line(canvas, pt1, pt2, 255, thick)
            
            # Dwell ink accumulation
            if k_norm[i] > k_dwell and rng.random() < dwell_prob:
                r = rng.integers(r_min, r_max + 1)
                cv2.circle(canvas, pt1, r, 255, -1)
                
    return canvas
