---
title: Colocalization Analysis
summary: Rigorous multi-channel colocalization using Pearson, Manders, Costes thresholds, ROI restriction, and shift controls.
tags: colocalization, pearson, manders, costes, multichannel
---

# Colocalization Analysis

## 1. Preconditions before computing coefficients
- Confirm exact channel identities and verify channels are spatially aligned (check for chromatic shift or stage drift; misaligned channels bias both Pearson *r* and Manders M1/M2 downward).
- Verify neither channel is clipped/saturated and that background offset is properly accounted for—unsubtracted constant background inflates Manders overlap and distorts Pearson *r*.
- Restrict correlation to the biologically relevant ROI (e.g. cell mask or compartment mask); including large empty background pixels artificially inflates Pearson *r* because both channels are simultaneously low outside cells.

## 2. Choosing and interpreting metrics
- **Pearson's *r*** measures linear intensity co-variation (insensitive to gain/offset, sensitive to background fraction and nonlinearity).
- **Spearman's ρ** captures monotonic non-linear co-variation.
- **Manders' M1 / M2** measure fractional signal overlap above threshold (sensitive to threshold choice—document Costes or manual thresholds explicitly).
- Prefer object-based colocalization (centroid distance or mask overlap) for discrete puncta/vesicles rather than pixel-wise correlation alone.

## 3. Controls and reporting
- Visually inspect both channels separately (`layers=[ch1]`, `layers=[ch2]`) and overlaid, plus cytofluorogram scatter behavior.
- Report exact ROI definition, background subtraction, threshold method, and whether Costes significance / spatial-shift randomization was checked.
