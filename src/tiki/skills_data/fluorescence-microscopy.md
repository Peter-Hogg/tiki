---
title: Fluorescence Microscopy
summary: Intensity quantification, background estimation, saturation checks, bleed-through awareness, and photobleaching hygiene.
tags: fluorescence, intensity, background, saturation, channels, bleaching
---

# Fluorescence Microscopy

## 1. Intensity integrity checks
- Check `saturated_frac` and `p99`/`max` in `tiki_state()`. Saturated pixels invalidate linear intensity comparisons and ratiometric measurements—flag this immediately.
- Keep raw intensity layers untouched for measurement. Never measure fluorescence intensities on display-stretched, auto-contrasted, or 8-bit converted copies.
- Check for camera offset / dark current (positive floor or negative clipped values after dark subtraction).

## 2. Multichannel hygiene
- Always verify channel identity (fluorophore / target) before acting. If a layer has a `C` axis, split channels (`Image ▸ Color ▸ Split Channels`) before single-channel thresholding or filtering.
- Consider spectral bleed-through, chromatic aberration (especially lateral/axial shift in 3D), and mismatched dynamic ranges across channels.

## 3. Background and uneven illumination
- Estimate background from verified cell-free regions (request background ROIs via `tiki_request_annotation` if ambiguous) or use rolling-ball / top-hat background subtraction with a radius larger than the largest target object.
- When subtracting background, verify the resulting distribution does not clip dim real signal to zero.
- For time-lapse fluorescence, check mean intensity over time for photobleaching before comparing early vs. late timepoints.
