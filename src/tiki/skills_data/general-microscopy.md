---
title: General Microscopy Analysis
summary: Core principles for inspecting dimensionality, physical calibration, raw data preservation, and visual verification in TIKI.
tags: microscopy, calibration, axes, metadata, workflow
---

# General Microscopy Analysis

## 1. Inspect before processing
- Call `tiki_state()` first to read shape, dtype, axes (`T`, `Z`, `C`, `Y`, `X`, `?`), physical steps/units, and per-plane intensity percentiles.
- Never assume an unknown axis (`?`) is `Z` or `T`. Ask the scientist or inspect metadata before projecting, filtering in 3D, or measuring traces.
- If `calibrated` is false and physical area/volume/velocity is requested, report pixel units clearly or request pixel spacing before calling `set_scale`.

## 2. Preserve raw observations
- Never overwrite raw image layers in place. Add derived images/labels as separate layers and save a `raw` checkpoint (`tiki_checkpoint`) before branching.
- Avoid lossy bit-depth conversions (e.g. `uint16`/`float32` → `uint8`) prior to intensity quantification; keep original bit depth for measurement.

## 3. Spatial & temporal inspection
- For 2D images, inspect `canvas` plus zoomed crops (`bbox`) of representative and difficult areas.
- For Z/T stacks or large datasets, use `tiki_snapshot(mode="sample", strategy="random")` for unbiased overview AND `strategy="high_variance"` or `z_montage`/`t_montage` for structure extremes.
- Record key biological objectives, verified metadata, and parameter rationales in `tiki_memory`.
