# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and intends to use [Semantic Versioning](https://semver.org/) for releases.

## [Unreleased]

## [0.2.0] - 2026-12-23

### Added

- Live **Agent Bridge** & stdio MCP server (`tiki-mcp`) with toolbar status indicator, token auth, execution guardrails, tiered permissions, persistent JSONL provenance ledger, layer identity tracking, activity log, visual inspection modes, checkpoints & verification, non-focus-stealing window policy, and 1-click local stdio **Plugins ▸ Setup MCP Client…** (`tiki.mcp_setup`) for Claude Desktop, Codex, Cursor, Antigravity, and VS Code.
- **Interactive AI Segmentation** (`Plugins ▸ AI Segmentation`): Interactive SAM window with Draw Box and zoom-scaled prompts, plus Cellpose and StarDist (TensorFlow) support via isolated `uv` sidecars.
- **Multi-threaded operations & lazy I/O**: background `QThread` task runner, multi-threaded processing ops, background streaming TIFF saves, and lazy TIFF/Dask caching.
- **2D/3D Frangi Vesselness** filter (`Process ▸ Filters`).
- Sphinx documentation, GitHub Pages deployment, and non-developer standalone installer guides (`installer/README.md`, Windows SmartScreen / macOS Gatekeeper / Linux walkthroughs, dynamic version in `docs/conf.py`).
- Better OME and acquisition metadata handling: namespace-agnostic OME-XML parser (`parse_ome_xml` with Greek `μm`, `<Plane DeltaT>` fallback, channel names/colors/wavelengths, `<Instrument>`/`<Objective>`/`<Detector>`/`<StageLabel>`), multi-series OME-TIFF reading (`read_tiff_scenes`), ScanImage & Micro-Manager TIFF metadata, extended CZI (`parse_czi_metadata`) / ND2 / LIF / OME-Zarr acquisition metadata, OME channel name/color roundtrip in `save_tiff`, channel-named `Split Channels`, and scrollable `Image ▸ Show Info…` window with raw metadata toggle & `.txt` export.
- Calibration-aware measurements in physical units: `convert_unit` / `spatial_unit` / `physical_scale_3d`, anisotropic perimeter & `Feret` metrics in `mask_stats` and 2D `particle_table`, calibrated point measurements, ROI Manager `Measure` calibration & line `Length`, 3D `Analyze Particles…` physical Min/Max size filters and mixed-unit guards, Results table `Summarize` (Mean/SD/Min/Max) & CSV unit headers, calibrated `ProfileWindow` / `TracesWindow` / Bleach / Motion Correction / Kymograph axes, physical kernel readouts in filters/Watershed/Enlarge/Make Band, `Set Scale…` pixel aspect ratio / Global / Remove Scale, and extended `Send to Notebook` `session.json` metadata.
- Everyday ImageJ stack and image commands: `Edit ▸ Invert`, `Image ▸ Adjust ▸ Size…`, `Process` (`Smooth` `Ctrl+Shift+S`, `Sharpen`, `Find Edges`, `Edge Detection…` [Canny, Sobel, Scharr, Prewitt, Roberts, LoG, DoG], `Find Maxima…`, `Math…`), `Process ▸ Filters` (`Convolve…` with presets, `Mean…`, `Minimum…`, `Maximum…`, `Variance…`, `Top Hat…`, `Unsharp Mask…` 2D/3D), `Process ▸ Labels ▸ Morphology…` (binary and per-label 2D/3D erode/dilate/open/close), `Image ▸ Stacks` (`Concatenate…`, `Images to Stack…`, `Hyperstack to Stack`, `Reverse`, `Remove Slices…`), and multi-window `Merge Channels`.
- Python Macro Recorder (`Plugins ▸ Macros ▸ Record…`), programmatic `MacroAPI` helpers (`open`, `save_tiff`, `filter`, `z_project`, `threshold`, `analyze_particles`, `set_scale`, `set_lut`), and folder `Process ▸ Batch ▸ Convert…` / `Run Macro…`.
- Zero-dependency Noise & FFT cleanup (`Process ▸ Noise`: `Despeckle`, `Remove Outliers…`, `Remove NaNs…`, `Add Noise`, `Add Specified Noise…`, `Salt and Pepper`; `Process ▸ FFT`: `FFT`, `Inverse FFT`, `Bandpass Filter…` with stripe suppression).
- Colocalization analysis (`Analyze ▸ Colocalization…`: Pearson's r, Spearman's ρ, Overlap R, Manders' M1/M2, Costes auto-thresholds, and cytofluorogram), Labels morphometry (`Process ▸ Labels`: calibrated `Distance Map`, 2D/3D `Skeletonize`, `Outline`, `Voronoi…`), `Edit ▸ Undo` (`Ctrl+Z`), and `Image ▸ Adjust ▸ Sync Display Across Windows` (plus `Channels Tool ▸ Sync to All Windows`).
- Reproducibility & safety hardening: fail-fast `tiki.run()` / `tiki.open()` in macros and batch runs, unified parameterized APIs so recorded `Convolve…`, `Edge Detection…`, `Resize`, `Math…`, `Find Maxima…`, Noise/FFT, Threshold, and Labels commands replay exact pixels and calibration, upfront collision and source-overwrite protection in `Process ▸ Batch ▸ Convert…`, configurable multiscene iteration policies (`all` / `first` / `active`) in `Process ▸ Batch ▸ Run Macro…`, lazy Dask size guards in `Edit ▸ Undo`, and HDF5 / OME-Zarr `container_key` preservation in `Send to Notebook`.
- Everyday ImageJ / workflow ergonomics: `Window ▸ Synchronize Windows…` (live pan/zoom, Z/T slice, and optional LUT/contrast sync across windows) plus `Window ▸ Tile` and `Window ▸ Cascade`, ROI Manager boolean operations (`More ▸ OR / AND / XOR`) and `Multi Measure` across all slices/frames, 3-point `Angle` toolbar tool with anisotropic angle measurement in Results, `Analyze ▸ Surface Plot…` (interactive 3D napari `Surface` heightmap), and `Process ▸ Registration…` (window-to-window & multi-channel chromatic alignment with subpixel Translation, Rigid, Similarity, and Affine models).
- Scientific human–agent collaboration & reproducibility infrastructure: structured error recovery codes (`tiki.errors`), 12 on-demand domain microscopy skills via MCP resources (`tiki://protocol`, `tiki://skills/<slug>`), non-blocking structured human feedback with per-object classification and stale-revision tracking (`tiki_request_annotation`, `tiki_get_feedback`), interactive side-by-side candidate comparison with synchronized zoom, in-place opacity, disagreement maps, ranking, and region-click feedback (`tiki_review_candidates`), machine-checkable JSON/YAML scientific contracts (`tiki_validate_contract`), lazy-safe visual sampling & `tile_id` follow-up crops (`tiki_snapshot(mode="sample")`), persistent epistemic working memory (`tiki_memory`), budgeted parameter exploration with Hungarian instance matching and split/merge metrics (`tiki_explore_parameters`), unified macro/workflow provenance manifests, branching, replay verification, and draft Methods (`tiki_macro`), separate Scientific Autonomy modes & resource budgets (`Plugins ▸ Scientific Autonomy`, `Edit ▸ Options ▸ Memory / Limits…`), and a deterministic headless scientific benchmark harness (`benchmarks/run_example_benchmark.py`).
- Hardened LLM control and reproducibility: expanded safe `tiki_action` segmentation primitives (`auto_threshold`, `watershed`, `fill_holes`, `clear_border_labels`, `split_channels`, `remove_nans`, `remove_outliers`, `bandpass_filter`, `activate`), multi-step atomic `tiki_action(steps=[...])` pipelines with automatic rollback on error (`rollback_on_error=True` default for pipelines, opt-in for `tiki_exec`), automatic pre-mutation baselines for fresh-state replay, explicit `window` targeting and `expected_revision` optimistic concurrency guards (plus top-level `active_layer`/`active_revision` and `tiki_state(window=...)`), self-correcting parameter signature errors (`INVALID_PARAMETER`), AST unbound-name detection catching hidden session-namespace leaks in recorded macros, checkpoint-aware clean macro distillation (`tiki_macro(action="distill")`), baseline-relative + numeric Results table replay verification with seed pinning, approval-gated `tiki_macro(action="batch_run")`, one-call reproducibility bundle export (`tiki_macro(action="export_bundle")` with `REPRODUCE.txt`), headless CLI workflow replay (`tiki --headless --run-macro`), and in-place layer reconciliation during checkpoint/replay restoration to avoid multi-window OpenGL churn.
- Human-in-the-loop annotation helpers & exports (`tiki.hitl`): `summarize_annotation_intensities`, `apply_object_feedback` (drop FPs/artefacts, local watershed split on merged objects, merge split objects), `filter_objects_by_examples` (few-shot `regionprops` linear classifier with active-learning `uncertain_ids`), `annotations_to_reference_mask`, active-learning `select_uncertain_objects`, temporary `highlight_objects` canvas callouts, zero-setup color-coded auto-armed napari annotation layers + click-to-zoom + single-key triage shortcuts in `HumanFeedbackWindow`, GeoJSON / CSV / calibrated Labels TIFF annotation exports (`export_annotations`), and toolbar **Send Selection** pill + compact human-vs-agent `live_focus` attribution in `tiki_state`.

## [0.1.0] - 2026-11-25

### Added

- ImageJ-style global toolbar controlling multiple napari windows.
- TIFF, OME-TIFF, ScanImage, Zeiss CZI and NumPy loading with cautious axis handling.
- ROI Manager with ImageJ ROI-set interoperability and multi-ROI traces.
- Thresholding, particle analysis, projections and common filters.
- Results tables, line profiles, stack traces and notebook export.
- Dedicated Brightness/Contrast dialog (`Ctrl+Shift+C`), Lookup Tables menu (`Fire`, `Cyan Hot`, `HiLo`, etc.) and per-channel contrast sliders in the Channels tool.
- `Duplicate…` / `Make Substack…` slice-range dialog, `Bin…` stack/spatial downsampling, lazy Dask `Image Sequence…` import (`Ctrl+Shift+I`), and calibrated ImageJ hyperstack / Labels TIFF saving.
- First-class rigid `Motion Correction…` (with dual-channel shift application and drift plot) and `Labels ▸ Watershed…` / `Fill Holes`.
- Live polyline `Plot Profile` (`Ctrl+K`) with adjustable width, Magic Wand & segmented-line toolbar tools, `Restore Selection` (`Ctrl+Shift+R`), `Enlarge / Shrink…`, `Make Band…`, `Clear / Clear Outside`, `Image ▸ Transform`, `Image ▸ Type` (8/16/32-bit & RGB flatten), `Set Measurements…`, and calibrated units in Results headers and status bar.
- Optional `[formats]` readers for Nikon `.nd2`, Leica `.lif`, lazy OME-Zarr `.zarr` (`File ▸ Import ▸ OME-Zarr…`), and HDF5 / MATLAB v7.3 `.h5`/`.hdf5`/`.mat`.
- Publication & talk exports: `File ▸ Export ▸ Snapshot (PNG / SVG)…` & `Analyze ▸ Tools ▸ Scale Bar…` (composite channels + ROI overlays + calibrated burned-in scale bar), `File ▸ Export ▸ Export Movie (MP4 / GIF / AVI)…` (with FPS, scale bar & timestamps), `Image ▸ Stacks ▸ Make Montage…`, and linked `Image ▸ Stacks ▸ Orthogonal Views` (`Ctrl+Shift+H`).
- Standalone app polish: lightweight startup splash screen (`--no-splash` to skip), `Help ▸ Check for Updates…`, GUI error dialogs with collapsible tracebacks & "Copy Error Details" button, `[all]` / `[video]` extras (`imageio-ffmpeg` + microscopy formats), and `Plugins ▸ Python Console…` (`Ctrl+Shift+J`).

## [0.0.1] - 2026-10-27

### Added

- First working TIKI prototype.

[Unreleased]: https://github.com/Peter-Hogg/tiki/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Peter-Hogg/tiki/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Peter-Hogg/tiki/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/Peter-Hogg/tiki/releases/tag/v0.0.1
