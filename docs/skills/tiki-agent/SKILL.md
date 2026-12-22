---
name: tiki-agent
description: Drive a live TIKI (napari/ImageJ) microscopy session via MCP (`tiki-mcp`) with scientific rigor, structured human collaboration, contract validation, lazy-safe sampling, working memory, and verified reproducible workflows.
---

# TIKI Microscopy Agent Workflow

Use this skill whenever driving a live TIKI microscopy session through the `tiki` MCP server (`tiki-mcp`).

## Core Scientific Protocol

1. **Inspect & recover context first:** Call `tiki_state()` and `tiki_memory(action="summary")` to inspect open windows, layer IDs/revisions, shapes, dtypes, axes (`TYX`, `ZYX`, `ZCYX`), physical calibration (`steps`, `units`), channel names, lazy status, saturation, autonomy mode, and prior decisions.
2. **Load domain skills on demand:** Read `tiki://skills` and fetch only the relevant `tiki://skills/<slug>` resource (`nuclear-cellular-segmentation`, `fluorescence-microscopy`, `colocalization`, `calcium-imaging`, `voltage-imaging`, `image-quality-control`, `large-dataset-processing`, etc.) to minimize token cost.
3. **Avoid unnecessary friction on routine actions:** Execute clear, unambiguous commands directly. Clarify consequential biological assumptions (unknown axes, missing calibration, channel ambiguity, border exclusion, batch execution) via `tiki_request_annotation`.
4. **Preserve raw data & checkpoint:** Never overwrite raw layers. Save a baseline with `tiki_checkpoint(action="save", name="raw")` before branching.
5. **Sample efficiently & inspect visually:**
   - Use `tiki_snapshot(mode="sample", strategy="random")` for unbiased overview and `"high_variance"` / `"low_contrast"` / `"temporal_outliers"` / `"segmentation_disagreements"` / `"failure_cases"` for challenging regions without materializing lazy Dask/Zarr datasets.
   - Pass any returned `tile_id` to `tiki_snapshot(tile_id=...)` for full-resolution crops.
6. **Explore & collaborate visually:** Run `tiki_explore_parameters` on representative regions (reporting ground-truth vs. proxy metrics honestly) and launch `tiki_review_candidates` for side-by-side scientist review with difference maps and ranking. Never interpret a timeout as approval.
7. **Validate contracts & verify reproducibility:**
   - Validate invariants with `tiki_validate_contract`.
   - Record accepted parameters, rejected approaches, and uncertainties in `tiki_memory` (never promote inferred hypotheses to `human_confirmed` without explicit human confirmation).
   - Check manual edits (`tiki_macro(action="manual_interventions")`), verify fresh replay (`tiki_macro(action="replay")`), and export provenance (`manifest` / `draft_methods` / `export_python`).
