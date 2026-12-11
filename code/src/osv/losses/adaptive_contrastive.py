"""
Sigmoidal adaptive-margin contrastive loss with symmetrical label smoothing and sample weighting.
"""

from typing import Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_sigmoidal_margin(
    epoch: float,
    m_min: float = 0.60,
    m_max: float = 1.10,
    k: float = 0.50,
    t0: float = 7.50
) -> float:
    """
    Computes dynamic decision margin:
        m(t) = m_min + (m_max - m_min) / (1 + exp[-k * (t - t0)])
    """
    return float(m_min + (m_max - m_min) / (1.0 + math.exp(-k * (epoch - t0))))


class AdaptiveContrastiveLoss(nn.Module):
    """
    Contrastive objective with sigmoidal margin, symmetrical label smoothing,
    and explicit hard-negative sample weighting.
    """
    def __init__(
        self,
        m_min: float = 0.60,
        m_max: float = 1.10,
        k: float = 0.50,
        t0: float = 7.50,
        fixed_margin: Optional[float] = None,
        label_smoothing: float = 0.05,
        synthetic_weight: float = 1.50
    ):
        super().__init__()
        self.m_min = m_min
        self.m_max = m_max
        self.k = k
        self.t0 = t0
        self.fixed_margin = fixed_margin
        self.label_smoothing = label_smoothing
        self.synthetic_weight = synthetic_weight
        
    def get_margin(self, epoch: float) -> float:
        if self.fixed_margin is not None:
            return float(self.fixed_margin)
        return compute_sigmoidal_margin(epoch, self.m_min, self.m_max, self.k, self.t0)
        
    def forward(
        self,
        distances: torch.Tensor,
        labels: torch.Tensor,
        epoch: float = 1.0,
        weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            distances: Pairwise Euclidean distances d_i in [0, 2].
            labels: 1.0 for genuine matching pairs, 0.0 for impostor pairs.
            epoch: Current training epoch (1-indexed).
            weights: Sample-level loss weights w_i (e.g., 1.50 for synthetic negatives).
        """
        margin = self.get_margin(epoch)
        eps = self.label_smoothing
        
        # Hinge delta [m - d]_+
        hinge_neg = F.relu(margin - distances)
        
        # Symmetrical label smoothing
        loss_pos = (1.0 - eps) * (distances ** 2) + eps * (hinge_neg ** 2)
        loss_neg = (1.0 - eps) * (hinge_neg ** 2) + eps * (distances ** 2)
        
        pos_mask = (labels == 1.0)
        neg_mask = (labels == 0.0)
        
        n_pos = pos_mask.sum().float()
        n_neg = neg_mask.sum().float()
        
        total_loss = torch.tensor(0.0, device=distances.device, requires_grad=True)
        
        if n_pos > 0:
            mean_pos = loss_pos[pos_mask].mean()
            total_loss = total_loss + mean_pos
            
        if n_neg > 0:
            neg_losses = loss_neg[neg_mask]
            if weights is not None:
                w_neg = weights[neg_mask]
                weighted_neg = (neg_losses * w_neg).sum() / (w_neg.sum() + 1e-8)
                total_loss = total_loss + weighted_neg
            else:
                total_loss = total_loss + neg_losses.mean()
                
        return total_loss
