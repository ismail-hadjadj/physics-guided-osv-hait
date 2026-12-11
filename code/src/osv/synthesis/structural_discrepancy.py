"""
Structural discrepancy calculation (S_diff = beta_ssim * (1 - SSIM) + beta_grad * D_grad).
"""

from typing import Tuple, Dict
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def compute_gradient_discrepancy(img1: np.ndarray, img2: np.ndarray, epsilon: float = 1e-6,
                                 sobel_ksize: int = 3) -> float:
    """
    Computes normalized gradient magnitude discrepancy between two signature images:
        D_grad = mean(|G1 - G2|) / (mean(G1) + mean(G2) + epsilon)
    """
    f1 = img1.astype(np.float32) / 255.0
    f2 = img2.astype(np.float32) / 255.0
    
    gx1 = cv2.Sobel(f1, cv2.CV_32F, 1, 0, ksize=sobel_ksize)
    gy1 = cv2.Sobel(f1, cv2.CV_32F, 0, 1, ksize=sobel_ksize)
    mag1 = np.sqrt(gx1**2 + gy1**2)
    
    gx2 = cv2.Sobel(f2, cv2.CV_32F, 1, 0, ksize=sobel_ksize)
    gy2 = cv2.Sobel(f2, cv2.CV_32F, 0, 1, ksize=sobel_ksize)
    mag2 = np.sqrt(gx2**2 + gy2**2)
    
    diff = np.abs(mag1 - mag2)
    mean_diff = float(np.mean(diff))
    denom = float(np.mean(mag1) + np.mean(mag2) + epsilon)
    return float(mean_diff / denom)


def compute_structural_discrepancy(
    img1: np.ndarray,
    img2: np.ndarray,
    beta_ssim: float = 0.50,
    beta_grad: float = 0.50,
    epsilon: float = 1e-6,
    sobel_ksize: int = 3,
) -> Tuple[float, Dict[str, float]]:
    """
    Computes combined structural discrepancy:
        S_diff = beta_ssim * (1 - SSIM) + beta_grad * D_grad
    """
    if img1.shape != img2.shape:
        raise ValueError(f"Image shapes must match: {img1.shape} vs {img2.shape}")
        
    s_val = float(ssim(img1, img2, data_range=255))
    ssim_term = max(0.0, 1.0 - s_val)
    
    grad_term = compute_gradient_discrepancy(img1, img2, epsilon=epsilon, sobel_ksize=sobel_ksize)
    
    s_diff = float(beta_ssim * ssim_term + beta_grad * grad_term)
    
    components = {
        "ssim": s_val,
        "ssim_discrepancy": ssim_term,
        "gradient_discrepancy": grad_term,
        "s_diff": s_diff
    }
    return s_diff, components
