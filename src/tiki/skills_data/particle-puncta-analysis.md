---
title: Particle and Puncta Analysis
summary: Sub-resolution spot detection, local maxima prominence tuning, background sensitivity, and per-cell puncta density.
tags: puncta, particles, spots, maxima, tophat, diffraction
---

# Particle and Puncta Analysis

## 1. Scale and diffraction awareness
- Puncta are often near the optical diffraction limit (2–6 pixels FWHM). Avoid aggressive smoothing or large median filters that erase dim spots.
- Top-hat or Difference-of-Gaussians (DoG) filtering matching the spot radius enhances puncta over slow cellular background while preserving local peaks.

## 2. Detection and parameter sensitivity
- Use `find_maxima` (prominence) or DoG/LoG + local peak detection rather than a single global intensity threshold when cellular background varies across cells.
- Puncta counts are highly sensitive to prominence/threshold. Always test sensitivity across a parameter range (`tiki_explore_parameters`) and report count stability explicitly.
- Visually inspect dim and dense regions with `tiki_snapshot(mode="sample", strategy="low_contrast")` and `strategy="high_variance"` and ask the scientist to mark `positive_example` / `false_positive` / `false_negative` points via `tiki_request_annotation` when signal-to-noise is borderline.

## 3. Normalization and reporting
- Report puncta density per unit area/volume (using calibrated µm² / µm³) or per segmented parent cell rather than raw unnormalized counts across fields with different cell density.
