---
title: Nuclear and Cellular Segmentation
summary: Best practices for 2D/3D nuclear and cellular instance segmentation, split/merge triage, border handling, and candidate review.
tags: segmentation, nuclei, cells, watershed, labels, instances
---

# Nuclear and Cellular Segmentation

## 1. Clarify biological criteria first
- Confirm whether the goal is **nuclei**, **whole cells**, or **subcellular compartments**, and whether touching objects must be separated (instance labels) or measured as bulk foreground.
- Ask if **border-touching objects** should be excluded from area/volume statistics (while noting that count density per field may use edge-inclusion rules such as forbidden-line counting).
- For Z-stacks, verify Z step vs. XY pixel size (`anisotropy`). Never apply isotropic 3D filters or 3D distance transforms when Z spacing is much coarser than XY unless physically scaled.

## 2. Compare candidate approaches
- Pre-smooth gently (e.g. Gaussian σ small relative to nuclear radius) to suppress shot noise without blurring touching boundaries.
- Use `tiki_explore_parameters` to test 2–3 candidate pipelines (e.g. threshold + watershed vs. different smoothing/min-distance/size filters) on representative crops, then present top options via `tiki_review_candidates`.
- Inspect both dense clusters (for **merge errors**) and irregular/mitotic nuclei (for **split errors**) at full pixel resolution (`contours` / `side_by_side` + `tile_id` crops).

## 3. Label integrity & validation
- Verify output is a non-negative integer instance label array (0 = background, 1..N = objects) aligned in shape and physical scale with the raw image.
- Validate via `tiki_validate_contract` and distinguish proxy quality metrics (area CV, count stability) from ground-truth accuracy.
