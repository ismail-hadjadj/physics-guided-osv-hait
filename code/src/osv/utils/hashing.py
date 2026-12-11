"""
Cryptographic SHA256 digest computation for files and configuration dictionaries.
"""

import hashlib
import json
import os
from typing import Any, Dict


def compute_file_sha256(filepath: str) -> str:
    """Computes SHA256 hexadecimal digest for a file on disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found for hashing: {filepath}")
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dict_sha256(data: Dict[str, Any]) -> str:
    """Computes deterministic SHA256 hexadecimal digest for a dictionary."""
    encoded = json.dumps(data, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
