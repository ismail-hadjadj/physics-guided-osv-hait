"""
Morphological skeleton extraction and junction/endpoint detection.
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize


def binarize_signature(image: np.ndarray) -> np.ndarray:
    """
    Standardizes input signature to binary representation (ink=1, background=0).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
        
    # Otsu thresholding with inversion
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return (binary > 0).astype(np.uint8)


def extract_skeleton(binary_image: np.ndarray) -> np.ndarray:
    """
    Extracts 1-pixel-wide medial axis skeleton using morphological thinning.
    """
    skeleton = skeletonize(binary_image > 0)
    return skeleton.astype(np.uint8)


def find_graph_nodes(skeleton: np.ndarray):
    """
    Identifies endpoints (degree=1) and junctions (degree>=3) on the skeleton.
    """
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=np.uint8)
    neighbor_count = cv2.filter2D(skeleton, -1, kernel) * skeleton
    
    endpoints = np.argwhere((neighbor_count == 1) & (skeleton == 1))
    junctions = np.argwhere((neighbor_count >= 3) & (skeleton == 1))
    
    return endpoints, junctions
