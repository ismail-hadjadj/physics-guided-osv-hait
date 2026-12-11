"""
Deterministic seed locking across Python, NumPy, PyTorch, and cuDNN.
"""

import os
import random
import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic_algorithms: bool = True):
    """Locks deterministic seeds across all random number generators."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(bool(deterministic_algorithms), warn_only=False)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
