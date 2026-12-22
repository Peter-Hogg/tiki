---
title: Statistical Interpretation
summary: Avoiding pseudoreplication, distinguishing proxy metrics from accuracy, reporting effect sizes, uncertainty, and biological units.
tags: statistics, uncertainty, units, bias, pseudoreplication
---

# Statistical Interpretation

## 1. Distinguish proxy metrics from biological truth
- Never present algorithm agreement (e.g. IoU between two automated methods), parameter stability, or visual plausibility as established biological ground-truth accuracy.
- Clearly label every reported metric as **ground-truth validated** (only when compared against independent scientist/reference annotations) vs. **unvalidated proxy**.

## 2. Guard against common bioimage statistical errors
- **Pseudoreplication:** Cells/puncta within one field of view or animal are technical subsamples, not independent biological replicates (`n`). Report both object counts and image/sample counts distinctly.
- **Selection bias:** Distinguish unbiased random samples (`selection_bias="unbiased_random"`) from intentionally chosen showcase or failure crops.
- **Multiple testing & p-hacking:** Never tune segmentation thresholds or size filters to achieve a desired group difference or p-value. Freeze parameters on training/pilot regions and evaluate on held-out regions/images.

## 3. Transparent reporting
- Always attach physical units (`µm`, `µm²`, `µm³`, `s`) or explicitly state `px` when uncalibrated.
- Report distribution summaries (median, IQR, mean, SD, min, max, sample count) and list known limitations, excluded border objects, and manual corrections.
