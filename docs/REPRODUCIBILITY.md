# Reproducibility scope and limitations

The final manuscript uses the publication_v1 configuration family. The historical source is retained except for removal of a machine-specific user-directory fallback in the environment helper. The original software license is unchanged. The verification script is a separate audit utility, not the original training evaluator.

Accepted residual limitations: historical trapezoidal AUC differs from rank-based AUC; historical ablation configuration hash discrepancy and incomplete executed configuration snapshots; checkpoint/pretrained tensors not independently verified; incomplete image-level leakage verification; unquantified seed collisions; no complete checkpoint-selection replay; supplementary/figure-coordinate inspection not exhaustive; no end-to-end training reproduction. Stored score verification does not establish checkpoint provenance. The sensitivity analysis is local OFAT, not joint optimization. No primary ablation contrast survives Holm correction at 0.05. Transfer protocols have unequal skilled-forgery exposure.

Original recorded environment: Python 3.10.9, PyTorch 2.14.0+cpu, timm 1.0.29, NumPy 1.26.4, scikit-learn 1.3.2, OpenCV 4.10.0, Windows 10 build 19045. These are historical recorded versions, not a tested install lock. Other dependency versions were incompletely recorded. The verification dependencies are separate.

The shared sensitivity-reference AUC is 0.931750, displayed as 0.9318 in the approved manuscript. CSVs retain full precision. The coordinate audit concerns earlier archived threshold arrays, not independent validation of every finalized figure pixel.
