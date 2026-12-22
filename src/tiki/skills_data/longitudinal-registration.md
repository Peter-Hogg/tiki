---
title: Longitudinal Registration
summary: Aligning multi-session or time-lapse microscopy volumes while preserving physical calibration, detecting drift, and verifying overlap.
tags: registration, alignment, drift, longitudinal, transforms
---

# Longitudinal Registration

## 1. Characterize deformation before transforming
- Inspect reference and moving images side-by-side (`tiki_snapshot`) and confirm matching pixel spacing, axis order, and channel correspondence.
- Choose the minimal transform model justified by the biology: translation/rigid for stage drift, similarity/affine for slight magnification/shear changes, non-rigid only when genuine tissue deformation is verified.

## 2. Interpolation and intensity preservation
- Use bilinear/bicubic interpolation for continuous intensity images, and **nearest-neighbor (`order=0`)** exclusively for integer `Labels` masks so label IDs are never blended into bogus intermediate integers!
- Track out-of-bounds border fill values (e.g. zeros or NaNs) so empty border margins are excluded from downstream intensity or area quantification.

## 3. Verification and multi-channel consistency
- Apply the identical transform computed from a structural reference channel (e.g. DAPI/membrane) to all dependent measurement channels.
- Verify alignment visually using composite/checkerboard overlays and zoomed landmarks (`tiki_snapshot(bbox=...)`) across multiple spatial corners, not just the image center.
