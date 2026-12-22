---
title: Calcium Imaging
summary: Motion correction, baseline F0 estimation, ΔF/F safety, neuropil contamination, and temporal trace extraction.
tags: calcium, dff, traces, motion-correction, time-series, gcamp
---

# Calcium Imaging

## 1. Verify temporal axis and motion first
- Confirm the `T` axis and frame rate (`step` in `s` or `ms`) in `tiki_state()`.
- Inspect temporal stability via `tiki_snapshot(mode="sample", strategy="temporal_outliers")` and `strategy="t_montage"` before drawing ROIs.
- If lateral drift or movement artefacts are present, run rigid motion correction (`Motion Correction…` / phase cross-correlation) and inspect residual shifts before extracting traces.

## 2. Safe ΔF/F and baseline estimation
- Check for camera/digitizer offset (values ≤ 0 or arbitrary baseline offset). Never divide by a zero or negative `F0`; subtract the true dark offset first and document it.
- Choose `F0` according to activity rate: median or low percentile (e.g. 10th–20th percentile) or sliding-window percentile for drifting/bleaching recordings; avoid simple mean `F0` in highly active cells.
- Check for photobleaching trends across the full recording before comparing early vs. late response amplitudes.

## 3. ROI & neuropil considerations
- Use `Correlation Image` or max/std projections to identify active somata without missing dim responding cells.
- In dense tissue (two-photon / widefield), consider surrounding annulus/neuropil background contamination (`Edit ▸ Selection ▸ Make Band…`) and clearly state whether neuropil subtraction was performed.
