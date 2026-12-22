---
title: Voltage Imaging
summary: High-speed optical electrophysiology: shot-noise sensitivity, polarity of ΔF/F, rapid bleaching, and sub-millisecond motion artefacts.
tags: voltage, gevi, spikes, bleaching, high-speed, dff
---

# Voltage Imaging

## 1. Sign and dynamic range awareness
- Many genetically encoded voltage indicators (GEVIs, e.g. ASAP/Voltron) have **negative-going** fluorescence changes on depolarization (`-ΔF/F`), whereas others are positive-going. Confirm indicator polarity with the scientist before interpreting peak signs!
- Voltage signals are typically small (1–10% ΔF/F) and fast (1–5 ms). Do NOT apply temporal smoothing that smears action potentials, and never convert to 8-bit before trace extraction.

## 2. Photobleaching and background
- High illumination power causes strong exponential photobleaching; inspect whole-frame mean over time and apply exponential or sliding-baseline detrending rather than a fixed initial `F0`.
- Subtract verified camera dark offset before computing fractional `ΔF/F`; otherwise baseline offset severely compresses apparent `ΔF/F` amplitude.

## 3. Spatial footprint and motion artefacts
- Membrane-localized indicators concentrate signal at the cell rim rather than the cytoplasm. Visually check ROI placement on mean/std projections and consider weighted or rim footprints rather than oversized circular ROIs that add background shot noise.
- Even sub-pixel motion creates steep false transients along bright membranes—check `temporal_outliers` and rigid drift diagnostics before calling spike events.
