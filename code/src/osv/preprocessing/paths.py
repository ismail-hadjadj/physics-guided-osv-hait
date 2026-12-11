"""
Ordered skeleton path and graph segment extraction.
"""

from typing import List
import numpy as np
import cv2


def trace_ordered_segments(skeleton: np.ndarray, min_segment_length: int = 5) -> List[np.ndarray]:
    """
    Decomposes skeleton into continuous, ordered 2D coordinate segments [(x, y), ...].
    Uses connected component and contour tracing to yield continuous curvilinear paths.
    """
    contours, _ = cv2.findContours(skeleton.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    segments = []
    
    for cnt in contours:
        pts = cnt.squeeze(axis=1) # (N, 2) where col 0 is x, col 1 is y
        if len(pts.shape) != 2 or pts.shape[0] < min_segment_length:
            continue
            
        # Ensure ordered float coordinate array
        segments.append(pts.astype(np.float64))
        
    return segments
