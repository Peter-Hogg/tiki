---
title: Workflow Reproducibility
summary: Separating exploratory history from verified executable macros, recording provenance, tracking manual edits, and fresh replay verification.
tags: reproducibility, macro, provenance, replay, batch, manifest
---

# Workflow Reproducibility

## 1. Maintain three distinct layers of records
1. **Activity history (`SessionLedger`):** Every exploratory step, failed trial, and GUI edit.
2. **Accepted executable workflow:** Clean, commented Python macro containing only the accepted reproducible steps—no dead trials or ad-hoc exploratory snippets.
3. **Scientific provenance:** Software versions, random seeds, input file paths/hashes, calibration, working memory assumptions, and human review decisions (`tiki_macro(action="manifest")`).

## 2. Handle manual interventions honestly
- Manual brush/eraser edits, ad-hoc single-image ROIs, and interactive corrections are **image-specific** and non-replayable in unattended batch runs.
- Inspect `tiki_macro(action="manual_interventions")` before exporting or batch-running; document manual edits explicitly in the draft methods (`tiki_macro(action="draft_methods")`).

## 3. Always verify fresh replay
- Before declaring a workflow reproducible, run `tiki_macro(action="replay")` (or `tiki_macro(action="verify", run=True, restore=True)`) in a clean namespace and verify that outputs match expected layer shapes, label counts, and measurements.
- Report any discrepancies, unrecorded mutations, or incomplete verification candidly.
