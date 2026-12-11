import os
import platform
import sys
import shutil
from typing import Dict, Any

import torch
import numpy as np
import sklearn
import cv2
import timm


import shutil
import os

def get_git_executable() -> str:
    """Finds git executable on PATH or via known fallback paths."""
    git_bin = shutil.which("git")
    if git_bin:
        return git_bin
    fallbacks = [
        r"C:\Program Files\Git\cmd\git.exe",
        r"C:\Program Files\Git\bin\git.exe"
    ]
    for fb in fallbacks:
        if os.path.exists(fb):
            return fb
    return "git"

def capture_environment_specifications() -> Dict[str, Any]:
    """Captures operating system, compiler, and core library versions."""
    return {
        "os": platform.platform(),
        "python": sys.version,
        "pytorch": torch.__version__,
        "timm": timm.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "opencv": cv2.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    }
