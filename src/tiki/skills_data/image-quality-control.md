---
title: Image Quality Control
summary: Systematic microscopy QC for saturation, clipping, NaNs/Infs, uneven illumination, focus drift, motion artefacts, and calibration gaps.
tags: qc, quality-control, saturation, noise, focus, artifacts
---

# Image Quality Control

## 1. Quantitative checks (before any downstream analysis)
- **Non-finite pixels:** Check for `NaN` or `±Inf` values; report exact counts and locations rather than silently ignoring them.
- **Saturation & clipping:** Flag high `saturated_frac` (pixels pinned at dtype max) or zero-floor truncation.
- **Constant / empty planes:** Detect blank or constant-intensity frames/Z-slices (`std == 0`) that break auto-thresholding or correlation.
- **Metadata & calibration:** Verify physical pixel size, Z-step, time interval, and channel labels are present and physically plausible (e.g. not screen DPI = 72).

## 2. Visual artefact screening
- Inspect both unbiased random patches (`strategy="random"`) and targeted extrema (`strategy="high_variance"`, `strategy="low_contrast"`, `strategy="temporal_outliers"`).
- Look for uneven illumination / vignetting, out-of-focus slices, hot pixels, striping/banding, photobleaching jumps, dust/debris, or stage jitter.
- Invite the scientist to mark `artefact` and `background` regions via `tiki_request_annotation` when artefacts could confound quantification.
