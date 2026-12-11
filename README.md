# Neuromotor Synthesis and Vision Transformers for Cross-Script Offline Signature Verification

Research companion repository for the HAIT manuscript by Ismail Hadjadj, Abdeljalil Gattal, Mouloud Ayad and Djaber Rouabhia.

**Release candidate — not yet published.** Confirm redistribution rights for benchmark-derived scores, code and figures, and obtain final coauthor approval before making this repository public. No publication DOI has been assigned.

## Reproduce reported metrics

From the repository root, in a Python virtual environment:

```sh
python -m pip install -r requirements-verification.txt
python verify_results.py
```

The verification script checks sanitized score hashes and independently recomputes test EER, rank-based AUC, combined-negative FAR at FRR 1% and 5%, validation AUC and paired statistics (including separate Holm corrections and exhaustive signed-rank permutations). Expected output: `PASS: 80 test arrays (77400 records), 90 validation arrays, 12 contrasts; reference values match.` A0 reuses the five CEDAR runs. EER and FAR in per-run CSVs are fractions; S1 EER and S2 differences are percentages and percentage points respectively.

| Benchmark | Skilled EER (%) |
|---|---:|
| CEDAR | 7.27 ± 4.29 |
| SigComp2011 Dutch | 22.09 ± 1.74 |
| SigComp2011 Chinese | 42.67 ± 3.68 |
| Chinese-8 → Dutch | 19.24 ± 2.21 |
| Dutch-8 → Chinese | 44.20 ± 3.81 |

## Repository contents

- `code/`: historical implementation and configurations; publication configurations are in `code/configs/canonical/publication_v1/`. Other configurations are historical, not authoritative for the final paper.
- `evidence/`: 80 test and 90 validation score arrays, corrected per-run and aggregate tables, supplementary S1/S2 CSVs and score provenance hashes.
- `figures/`: seven finalized manuscript figures.
- `docs/`: limitations and release notes.
- `SHA256SUMS.txt`: integrity manifest for all packaged files except itself. On systems with GNU coreutils, run `sha256sum -c SHA256SUMS.txt`.

## Training and data access

CEDAR and SigComp2011 Dutch/Chinese are third-party signature benchmarks. Obtain access from their original providers under applicable terms. No signature images, writer or pair identifiers, checkpoint binaries or pretrained tensors are distributed here. Score arrays contain only distance, label and pair type; they are derivative data, not certified anonymous. Checkpoints are available from the corresponding author on reasonable request, subject to applicable permissions.

The historical training source is provided for inspection, not as a tested turnkey training release. Original split files, full executed snapshots and checkpoint binaries are absent. See `docs/REPRODUCIBILITY.md`. The original evaluator retains its historical trapezoidal AUC implementation; use `verify_results.py` for the corrected rank-based AUC. No end-to-end training or checkpoint inference has been reproduced in this package.

## Citation and license

Use `CITATION.cff` for provisional citation metadata. The original MIT software license is preserved; it does not grant rights over third-party data or establish a license for derivative evidence or figures. Contact the authors regarding those materials.
