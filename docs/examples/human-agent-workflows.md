# Example Human–Agent Scientific Workflows in TIKI

These walkthroughs illustrate how a scientist and an AI agent collaborate inside
TIKI while preserving raw data, calibration, biological judgment, and
reproducibility.

---

## Workflow 1: Nuclear Segmentation with Candidate Comparison & Contract Validation

1. **Inspect & recover context**
   - Agent calls `tiki_state()` to inspect shape, axes (`ZYX` or `YX`), physical
     pixel size (`µm`), channel names, and saturation (`saturated_frac`).
   - Agent loads on-demand domain guidance via MCP resource
     `tiki://skills/nuclear-cellular-segmentation`.
   - Agent records the biological objective in working memory:
     `tiki_memory(action="add", category="objective", content="Segment DAPI nuclei and quantify calibrated area", origin="agent_inferred")`.
2. **Protect original observations & sample efficiently**
   - Agent saves a baseline checkpoint:
     `tiki_checkpoint(action="save", name="raw")`.
   - Agent inspects both unbiased random tiles and high-variance dense clusters:
     `tiki_snapshot(mode="sample", strategy="random", n_samples=4, seed=42)` and
     `tiki_snapshot(mode="sample", strategy="high_variance", n_samples=4)`.
   - Agent inspects a dense cluster at full pixel resolution using a returned
     `tile_id`: `tiki_snapshot(tile_id="tile_...")`.
3. **Explore candidates & review side-by-side with the scientist**
   - Agent runs budgeted exploration with intermediate caching:
     `tiki_explore_parameters(operation="tophat_threshold", param_space={"sigma": [1.0, 1.5], "watershed_min_distance": [0, 5, 8], "min_size": [40]}, add_top_k_layers=3)`.
   - Agent launches interactive side-by-side review without duplicating stacks:
     `tiki_review_candidates(candidates=[...], prompt="Which candidate splits touching nuclei without over-splitting?")`.
   - Scientist toggles the **Disagreement Map**, adjusts **Overlay Opacity**,
     zooms into clusters (synchronized across all panels), adds a region note,
     and accepts candidate `#2` (or clicks **Reject All** if none fits).
4. **Validate contract & verify fresh replay**
   - Agent runs `tiki_validate_contract(contract="nuclear_segmentation")` and
     confirms all `hard_requirement` checks pass.
   - Agent cleans the recorded macro, checks for manual edits via
     `tiki_macro(action="manual_interventions")`, runs fresh replay
     verification (`tiki_macro(action="replay", checkpoint_name="raw")`),
     and generates a draft Methods paragraph (`tiki_macro(action="draft_methods")`).

---

## Workflow 2: Interactive QC & Spatial Error Correction on Ambiguous Regions

1. **Automated QC screening**
   - Agent reads `tiki://skills/image-quality-control` and calls `tiki_state()` +
     `tiki_snapshot(mode="sample", strategy="failure_cases")`.
2. **Non-blocking structured annotation request**
   - Agent submits an async request (`wait=false`):
     `tiki_request_annotation(request_type="artefact", prompt="Mark debris/artefact regions and clean background ROIs", categories=["artefact", "background", "uncertain"])`.
   - TIKI stays completely responsive; the scientist pans/zooms in napari,
     places Points or ROIs, and clicks **Submit** (or **Defer** / **Cancel**).
   - Even if the agent disconnects and a fresh agent reconnects later,
     `tiki_get_feedback(request_id=...)` retrieves the persistent annotations
     together with physical calibration, Z/T slice position, and automatic
     stale-revision checks.

---

## Workflow 3: Safe Large Lazy Dataset Inspection & Batch Sign-Off

1. **Out-of-core inspection**
   - Agent sees `lazy: true` in `tiki_state()` and reads `tiki://skills/large-dataset-processing`.
   - Agent runs `tiki_snapshot(mode="sample", strategy="z_montage", n_samples=6, max_memory_mb=64)` — only the 6 requested slices are loaded from Dask/Zarr.
2. **Explicit human approval before batch processing**
   - After validating parameters on representative crops and verifying fresh
     replay, the agent requests explicit sign-off:
     `tiki_request_annotation(request_type="batch_approval", prompt="Approve running verified nuclear pipeline on 48 TIFF files?")`.
   - A timeout NEVER counts as approval; batch processing proceeds only after
     explicit `approved: true`.
