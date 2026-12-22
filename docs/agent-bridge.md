# AI Agent Bridge (MCP & Live Session API)

TIKI can expose a **live, opt-in local bridge** so AI agents (Antigravity,
Claude Desktop, Cursor, or your own scripts) can inspect open images, navigate
slices and contrast safely, see the napari canvas via snapshots, run analysis
live on your screen, compare pipelines, and automatically record every
successful step into a verified, reproducible Python macro.

## Enabling the bridge

The bridge is **off by default** and binds only to a user-only local socket (no
network port is opened). Enable it in any of three ways:

- Click the **Agent** indicator pill on the right side of the TIKI toolbar
  (right-click it anytime for the **Agent Activity Log**, **Permissions**, or
  **Pause Agent**).
- Toggle **Plugins → Agent Bridge (MCP / Live API)**.
- Launch TIKI from the command line with `--agent-bridge` (add `--headless` for
  offscreen automation):

```bash
tiki --sample --agent-bridge
tiki --headless --agent-bridge image.tif
```

### Toolbar status indicator

The pill on the right side of the toolbar shows live connection status and acts
as a one-click toggle (right-click for the control menu):

- **Gray dot (`Agent`):** Bridge is off.
- **Orange dot (`Agent`):** Bridge is on and listening for a client.
- **Green dot (`<Client>`):** An agent is actively connected (displays the
  agent's name, e.g. `Antigravity`, `Claude`, `tiki-mcp`, or `CLI`).
- **Yellow dot (`<Client> (paused)`):** Connected, but mutating actions are
  paused by the user.

## Connecting an MCP client (`tiki-mcp`)

TIKI ships a zero-dependency stdio MCP server (`tiki-mcp`, or
`python -m tiki.mcp_server`). Point your MCP-capable client at it:

```json
{
  "mcpServers": {
    "tiki": {
      "command": "tiki-mcp"
    }
  }
}
```

*(If running from a virtual environment, use the full path such as
`/path/to/tiki/.venv/bin/tiki-mcp`.)*

### Available MCP tools

| Tool | Permission tier | What it does |
|---|---|---|
| `tiki_state` | Read-only | Inspect open windows, layers (shapes, dtypes, axes, physical scale/units, contrast, **per-plane intensity percentiles/stats**, label counts), ROIs, checkpoints, Results summary, Macro Recorder status, and auto-generated `MacroAPI` signatures (`include_commands=True`). |
| `tiki_snapshot` | Read-only | Capture a PNG snapshot in `canvas`, `contours`, `side_by_side`, `montage`, or lazy-safe `sample` contact-sheet mode (`uniform`, `random`, `representative`, `high_variance`, `low_contrast`, `temporal_outliers`, `segmentation_disagreements`, `failure_cases`, `z_montage`, `t_montage`), with `bbox` / `roi_index` / `tile_id` full-resolution crops and `layers` isolation. |
| `tiki_view` | Read-only | Safe UI navigation: switch windows, scrub Z/T sliders (`axis_step` / `step`), toggle 2D/3D (`ndisplay`), adjust layer visibility/opacity/contrast/colormap, or reset camera view. |
| `tiki_results` | Read-only (`get`) | Read the full Results table (columns, physical units, rows, and Mean/SD/Min/Max summary) or clear it. |
| `tiki_compare` | Read-only | Quantitatively compare two `Labels` layers (object counts, area distributions, foreground IoU/Dice, Hungarian instance F1, split/merge errors, boundary F1 — distinguishing inter-layer agreement from ground truth) or two `Image` layers (MAE, RMSE, Pearson *r*). |
| `tiki_action` | TIKI API Only | Call whitelisted `MacroAPI` operations (`filter`, `threshold`, `auto_threshold`, `watershed`, `fill_holes`, `clear_border_labels`, `split_channels`, `z_project`, `analyze_particles`, `find_maxima`, `edge_detection`, `morphology_labels`, `voronoi`, `math`, `resize`, `remove_nans`, `remove_outliers`, `bandpass_filter`, `set_lut`, `set_scale`, etc.) with optional `window` & `expected_revision` guards and self-correcting parameter signature errors. |
| `tiki_checkpoint` | Read-only (`save`/`list`) / API (`restore`) | Save and restore named snapshots of layers, ROIs, and Results to branch and compare pipelines. |
| `tiki_exec` | Full Python | Run Python inside TIKI with `tiki` (`MacroAPI`) and `np` in a persistent session namespace (configurable `timeout` up to 300s). Returns a state diff and records successful steps. |
| `tiki_macro` | Read-only (`get`/`verify`/`distill`/`manifest`/`draft_methods`/`manual_interventions`/`branches`) / Edit | Read, edit, save, distill clean macros from the ledger (`distill`), verify syntax & unbound variables (`verify`), fresh-replay with numeric Results comparison (`replay`), export executable Python or full reproducibility bundles (`export_bundle`), draft Methods, inspect manual interventions, and manage analysis branches. |
| `tiki_ask_user` | Interactive | Simple synchronous prompt to the user inside TIKI (prefer `tiki_request_annotation` for non-blocking structured feedback). |
| `tiki_request_annotation` | Interactive | Non-blocking structured request for points, ROIs, background/artefact marks, mask corrections, per-object classification (`request_type="classify_objects"` with `labels_layer`/`label_ids`), boundary reviews, batch approval, or clarifying assumptions. Returns an async `request_id`; timeouts NEVER count as approval. |
| `tiki_review_candidates` | Interactive | Launch a non-modal side-by-side candidate comparison window with synchronized zoom/pan, adjustable in-place overlay opacity, disagreement map, object summaries, ranking, accept, and reject-all controls (zero array duplication). |
| `tiki_get_feedback` | Read-only | Retrieve persistent feedback requests and structured annotations (surviving agent disconnects/reconnects) with automatic stale-revision detection. |
| `tiki_validate_contract` | Read-only | Validate JSON/YAML scientific contracts (or built-in templates) separating `hard_requirement`, `scientific_assumption`, `diagnostic_warning`, and `human_review_required` findings (explicitly reporting `inspected_scope`). |
| `tiki_memory` | Read-only / Log | Persistent scientific working memory (`summary`, `get`, `add`, `confirm`, `markdown`, `export`) enforcing epistemic boundaries between `agent_inferred` and `human_confirmed` entries. |
| `tiki_explore_parameters` | Read-only / API | Budgeted parameter exploration (grid, seeded random, explicit) with intermediate caching, ground-truth instance metrics (including split/merge & boundary F1) or explicitly labeled proxy diagnostics, held-out validation, and numbered candidate galleries. |
| `tiki_undo` | Edit | Undo the last undoable action in TIKI (`Edit → Undo`). |

### MCP Resources & Prompts

`tiki-mcp` exposes standard MCP resources (including on-demand domain skills served directly from TIKI's version-controlled library) and workflow prompts:

- **Resources:**
  - `tiki://state` (live JSON), `tiki://macro` (recorded Python), `tiki://results.csv` (CSV export), `tiki://api` (auto-generated `MacroAPI` & `tiki.ops` reference)
  - `tiki://protocol` (default 11-step scientific protocol), `tiki://skills` (index of 12 domain skills), `tiki://skills/<slug>` (on-demand Markdown skills: `general-microscopy`, `fluorescence-microscopy`, `nuclear-cellular-segmentation`, `particle-puncta-analysis`, `colocalization`, `calcium-imaging`, `voltage-imaging`, `longitudinal-registration`, `image-quality-control`, `large-dataset-processing`, `statistical-interpretation`, `workflow-reproducibility`)
  - `tiki://memory` (distilled working memory JSON), `tiki://feedback` (persistent human feedback JSON), `tiki://workflow/manifest` (provenance manifest JSON)
- **Prompts:** `scientific_protocol`, `load_skill`, `segment_and_measure`, `compare_segmentation_candidates`, `inspect_and_enhance`, `colocalization_analysis`, `cleanup_and_verify_macro`, `validate_and_export_workflow`.
- **Optional workspace integrations:** Ready-to-copy templates are provided at `docs/examples/AGENTS.md`, `docs/examples/CLAUDE.md`, `docs/examples/contracts/`, and `docs/examples/human-agent-workflows.md`.

### Scientific Autonomy Modes, Resource Budgets & Structured Error Recovery

Execution permissions (`Read-Only`, `TIKI API Only`, `Full Python`) are kept strictly separate from **Scientific Autonomy** (`Plugins → Scientific Autonomy`: `Assistant`, `Collaborative`, `Autonomous`, `Research`) and local resource budgets (`max_runtime_s`, `max_ram_mb`, `max_gpu_mb`, `max_candidates`, `max_snapshot_size`, `max_output_mb`).

All Agent Bridge errors include a structured `error_detail` payload with machine-readable recovery codes (`AXIS_MISMATCH`, `CALIBRATION_MISSING`, `CHANNEL_AMBIGUOUS`, `MEMORY_BUDGET_EXCEEDED`, `INVALID_LABELS`, `STALE_REVISION`, `INCOMPATIBLE_DIMENSIONS`, `NONFINITE_VALUES`, `LOSSY_CONVERSION`, `MANUAL_REVIEW_REQUIRED`, `RESOURCE_BUDGET_EXCEEDED`, etc.), current session state, expected vs. actual values, corrective actions, and preserved underlying exception details.

### Atomic Pipelines, Rollback, Auto-Baselines & Headless CLI Replay

- **Multi-step safe pipelines (`tiki_action(steps=[...])`):** Execute a full segmentation/measurement chain in a single MCP round-trip with upfront validation, explicit `window` targeting, `expected_revision` concurrency guards, and automatic rollback (`rollback_on_error=True`) if any step fails.
- **Opt-in rollback on `tiki_exec` errors:** Pass `rollback_on_error=True` to `tiki_exec` so Python exceptions mid-script automatically restore the viewer's layers, ROIs, Results, and macro recorder instead of leaving partial mutations behind.
- **Automatic pre-mutation baselines:** TIKI automatically snapshots each window's untouched initial state before the first mutation (within configured lazy/memory budgets), so `tiki_macro(action="replay")` works cleanly even if the agent did not manually save a `'raw'` checkpoint.
- **Checkpoint-aware distillation & approval-gated batch runs:** `tiki_macro(action="distill", apply=True)` drops failed calls, undone steps, and exploratory branches reverted via `tiki_checkpoint(action="restore")`. `tiki_macro(action="batch_run", input_dir=..., output_dir=...)` applies the verified workflow to a folder after checking `batch_safe` / unbound names and enforcing pre-approval in `Assistant` / `Collaborative` modes.
- **Headless CLI workflow replay:** Any exported `workflow.py` (or `export_bundle` folder) can be replayed offline without a GUI:

```bash
tiki --headless --run-macro workflow.py ./dataset_folder --output-dir ./replayed_outputs --seed 42
```

### Human-in-the-Loop Annotation Helpers & Exports

- **Annotation-to-action helpers (`tiki_action`):**
  - `summarize_annotation_intensities(request_id)` samples image intensities at human foreground/background/artefact clicks or ROIs and suggests an optimal starting threshold with SNR and separation margin.
  - `apply_object_feedback(request_id)` drops `false_positive`/`artefact` objects, runs local watershed splitting only on `merged_objects`, and merges `split_object` groups into a new calibrated `Labels` layer.
  - `filter_objects_by_examples(request_id)` trains a fast zero-dependency few-shot classifier on `regionprops` features from human positive vs. negative examples and returns ranked `uncertain_ids` for active learning.
  - `annotations_to_reference_mask(request_id)` converts human points/ROIs or classified objects into a calibrated reference `Labels` layer for `tiki_explore_parameters(reference_layer=...)`.
- **Active-learning triage & visual callouts:** `select_uncertain_objects()` (also used automatically by `tiki_request_annotation(request_type="classify_objects")` when `label_ids` is omitted) prioritizes potential merges, size outliers, dim objects, and candidate disagreements; `highlight_objects()` draws temporary numbered callout rings / focus boxes on the napari canvas.
- **Zero-setup `HumanFeedbackWindow` ergonomics:** `auto_arm=True` automatically creates and selects color-coded napari annotation layers (`TIKI Annotation: ...`) in drawing mode, auto-captures drawn points/ROIs on Submit, supports click-to-zoom on flagged objects, and provides single-key triage shortcuts (`1` positive, `2` FP, `3` merged, `4` split, `5` artefact, `U` uncertain, `Space` next).
- **Standard annotation exports:** Export human points, ROIs, object classifications, and masks to `geojson`, `csv`, or calibrated `labels_tiff` via `tiki_get_feedback(export_path=..., export_format=...)`, `tiki_action(method="export_annotations", ...)`, or the **Export…** button in `HumanFeedbackWindow`.
- **1-Click Local MCP Setup & Toolbar Send Selection:** Open **Plugins ▸ Setup MCP Client…** (or right-click the **Agent** pill) to configure **Claude Desktop**, **Codex**, **Cursor**, **Antigravity**, or **VS Code** over 100% local `stdio` MCP (with automatic `.bak` backups). While the bridge is running, the toolbar **Send Selection** pill sends your active ROI/Points/label straight into `tiki_state()['live_focus']` and copies a compact pointer to the clipboard.

### Headless Scientific Benchmark Harness

Run deterministic local ablation benchmarks (zero paid API keys required):

```bash
python benchmarks/run_example_benchmark.py
```

See `src/tiki/benchmark.py` for synthetic ground-truth datasets (`nuclei_2d_touching`, `nuclei_3d_anisotropic`, `multichannel_qc_trap`, `large_lazy_dask`), ablation toggles (`AblationConfig`), and custom local/frontier LLM adapter integration.

## Agent Activity Log & Tiered Permissions

Open **Plugins → Agent Activity Log…** (or right-click the toolbar `Agent` pill)
to supervise connected agents in real time:

- See every tool call, timestamp, summary, layer/ROI/Results diff, duration, and
  status.
- Switch between three permission tiers under **Plugins → Agent Permissions**:
  1. **Read-Only (default):** Inspect state/stats, capture snapshots, compare
     layers, and navigate views (`tiki_view`).
  2. **TIKI API Only:** Adds structured `tiki_action` calls to whitelisted
     `MacroAPI` methods and checkpoint restores — no arbitrary Python execution.
  3. **Full Python Execution:** Enables `tiki_exec` (still prompts once on first
     request if not explicitly enabled).
- Click **Pause Agent** at any time to block incoming mutating actions while you
  inspect or manually edit in napari, or click **Undo Last** to revert a step.

## Command-line client (`python -m tiki.bridge`)

You can also talk to a running TIKI session directly from a terminal:

```bash
python -m tiki.bridge ping
python -m tiki.bridge state --commands
python -m tiki.bridge exec 'tiki.z_project("max")' --comment 'Max projection'
python -m tiki.bridge snapshot --mode side_by_side --out view.png
python -m tiki.bridge compare 'cells.tif labels' 'cells.tif labels [1]'
python -m tiki.bridge results get
python -m tiki.bridge macro verify
python -m tiki.bridge activity
```

Pass `--socket <name>` (or set `TIKI_BRIDGE_SOCKET`) to target a specific TIKI
instance, `--timeout <seconds>` for heavy operations, and `--client <name>` to
label your connection on the toolbar pill.

## Security & Threat Model

```{warning}
**Enabling Full Python execution (`tiki_exec`) grants full user-level code execution.**
Code executed through `tiki_exec` runs inside TIKI's Python process with the same
filesystem, network, and OS permissions as your user account (identical to running
a local Python script or TIKI macro). Prefer **Read-Only** or **TIKI API Only**
mode whenever arbitrary Python is not required.
```

### Built-in safeguards
- **Opt-in by default:** The bridge never listens until you explicitly enable it
  (toolbar pill, **Plugins → Agent Bridge**, or `--agent-bridge`).
- **Local, user-only socket:** Uses `QLocalServer.UserAccessOption` on a per-user,
  per-display local socket (`tiki-agent-<uid>-<display>`)—no TCP port is opened
  and other OS users cannot connect.
- **Per-session bearer token (`0600`):** Every time the bridge starts, it
  generates a fresh 256-bit random token written to a user-only (`0600`) file in
  `~/.config/tiki/` and deleted on stop.
- **Tiered permissions & Pause button:** Starts in **Read-Only** mode, prompts
  before escalating to **TIKI API Only** or **Full Python Execution**, and can
  be paused or stopped with one click.
- **Live audit trail & clean macro recording:** Every request is logged in the
  **Agent Activity Log**, only successful operations are recorded into the Macro
  Recorder, and `tiki_macro(action="verify")` validates the final script in a
  clean namespace.
- **Zero extra dependencies:** `tiki.bridge`, `tiki.agent_ui`, and
  `tiki.mcp_server` rely only on Qt and the Python standard library.
