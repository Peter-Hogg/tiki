---
name: tiki-agent
description: Drive a live TIKI (napari/ImageJ) microscopy session via MCP (`tiki-mcp`) with rigorous visual verification, safe read-only exploration, branch-and-compare workflows, and clean reproducible Python macros.
---

# TIKI Microscopy Agent Workflow

Use this skill whenever driving a live TIKI microscopy session through the `tiki` MCP server (`tiki-mcp`).

## Core Principles

1. **Inspect before acting:** Always start with `tiki_state(include_commands=True)` to inspect open windows, layer shapes/dtypes, axis roles (`TYX`, `ZYX`, `CZYX`), physical calibration (`steps`, `units`), and per-plane intensity percentiles (`stats`).
2. **Navigate read-only first:** Use `tiki_view` to scrub Z/T slices (`axis_step={"Z": 5}`), toggle 2D/3D (`ndisplay`), adjust `contrast_limits` / `auto_contrast`, or change colormaps without requiring Python execution.
3. **Always visually verify:** Use `tiki_snapshot`:
   - `mode="canvas"` for the general view
   - `mode="montage"` (`montage_slices=6`) to scan a 3D Z-stack or time-lapse in a single call
   - `mode="side_by_side"` or `mode="contours"` to judge segmentation boundaries
   - `bbox=[y0, x0, y1, x1]` or `roi_index=0` to zoom in at full pixel resolution
   - `layers=["raw", "labels"]` to isolate specific channels or overlays
4. **Checkpoint before branching:** Before testing segmentation or filtering pipelines, save a baseline with `tiki_checkpoint(action="save", name="raw")`. If you compare two methods, use `tiki_compare(layer_a=..., layer_b=...)` to report object counts, area distributions, and IoU/Dice or Pearson r.
5. **Prefer least privilege:** Use `tiki_action` for standard `MacroAPI` operations (`filter`, `threshold`, `z_project`, `analyze_particles`, `find_maxima`, `edge_detection`, `morphology_labels`, `voronoi`, `math`, `resize`, `set_lut`, `set_scale`) before reaching for arbitrary Python in `tiki_exec`.
6. **Collaborate with the user:** If a visual decision is ambiguous or manual ROI/point input would help, call `tiki_ask_user` to pause and ask the user directly inside TIKI.
7. **Leave a clean, verified macro:** At the end of every analysis:
   - Read the recorded macro with `tiki_macro(action="get")`
   - Replace exploratory steps with a clean, commented script via `tiki_macro(action="replace", code=...)`
   - Validate syntax and `tiki.*` calls with `tiki_macro(action="verify")` (and `run=True` on a clean checkpoint if appropriate)
   - Present it to the user with `tiki_macro(action="open_editor")`
