"""
Statistical analysis engine: mean, standard deviation, Student's t 95% CIs, and hypothesis tests.
"""

from typing import List, Tuple, Dict, Any
import numpy as np
import scipy.stats as stats


def compute_mean_sd_ci(values: List[float]) -> Dict[str, Any]:
    """Computes mean, sample SD (ddof=1), and Student's t 95% confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": [0.0, 0.0], "n": 0}
    mean = float(np.mean(arr))
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci95": [mean, mean], "n": 1}
        
    std = float(np.std(arr, ddof=1))
    se = std / np.sqrt(n)
    h = float(stats.t.ppf(0.975, df=n - 1) * se)
    return {
        "mean": mean,
        "std": std,
        "ci95": [float(mean - h), float(mean + h)],
        "n": n
    }


def compute_paired_comparison(a: List[float], b: List[float]) -> Dict[str, Any]:
    """Computes paired t-test and Wilcoxon signed-rank test between matched runs."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    stats_diff = compute_mean_sd_ci(diff.tolist())
    
    t_stat, p_val_t = stats.ttest_rel(arr_a, arr_b)
    try:
        w_stat, p_val_w = stats.wilcoxon(arr_a, arr_b)
    except Exception:
        w_stat, p_val_w = float("nan"), float("nan")
        
    return {
        "delta_mean": stats_diff["mean"],
        "delta_std": stats_diff["std"],
        "delta_ci95": stats_diff["ci95"],
        "t_statistic": float(t_stat),
        "p_value_t": float(p_val_t),
        "p_value_wilcoxon": float(p_val_w)
    }
