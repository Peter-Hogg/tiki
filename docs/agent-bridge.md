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
| `tiki_snapshot` | Read-only | Capture a PNG snapshot in `canvas`, `contours` (crisp 1px label outlines), `side_by_side` (raw vs. contours), or `montage` (Z/T stack strip) mode, with optional `bbox` / `roi_index` pixel crops and `layers` isolation. |
| `tiki_view` | Read-only | Safe UI navigation: switch windows, scrub Z/T sliders (`axis_step` / `step`), toggle 2D/3D (`ndisplay`), adjust layer visibility/opacity/contrast/colormap, or reset camera view. |
| `tiki_results` | Read-only (`get`) | Read the full Results table (columns, physical units, rows, and Mean/SD/Min/Max summary) or clear it. |
| `tiki_compare` | Read-only | Quantitatively compare two `Labels` layers (object counts, area distributions, foreground IoU/Dice) or two `Image` layers (MAE, RMSE, Pearson *r*). |
| `tiki_action` | TIKI API Only | Call whitelisted `MacroAPI` operations (`filter`, `threshold`, `z_project`, `analyze_particles`, `find_maxima`, `edge_detection`, `morphology_labels`, `voronoi`, `math`, `resize`, `set_lut`, `set_scale`, etc.) without arbitrary Python execution. Returns a state diff and records a clean macro line. |
| `tiki_checkpoint` | Read-only (`save`/`list`) / API (`restore`) | Save and restore named snapshots of layers, ROIs, and Results to branch and compare pipelines. |
| `tiki_exec` | Full Python | Run Python inside TIKI with `tiki` (`MacroAPI`) and `np` in a persistent session namespace (configurable `timeout` up to 300s). Returns a state diff and records successful steps. |
| `tiki_macro` | Read-only (`get`/`verify`) / Edit | Get, append, replace, clear, **verify** (AST syntax + `MacroAPI` check + optional clean-room `run=True`), open in the **Macro Editor**, or save the recorded macro. |
| `tiki_ask_user` | Interactive | Prompt the user inside TIKI with a question, quick-choice buttons, or request to draw/adjust ROIs before continuing. |
| `tiki_undo` | Edit | Undo the last undoable action in TIKI (`Edit → Undo`). |

### MCP Resources & Prompts

`tiki-mcp` also exposes standard MCP resources and workflow prompts:

- **Resources:** `tiki://state` (live JSON), `tiki://macro` (recorded Python),
  `tiki://results.csv` (CSV export), `tiki://api` (auto-generated `MacroAPI` &
  `tiki.ops` reference).
- **Prompts:** `segment_and_measure`, `inspect_and_enhance`,
  `colocalization_analysis`, `cleanup_and_verify_macro`.
- **Agent Skill:** A ready-to-use `SKILL.md` for Antigravity / Claude / Cursor
  is included at `docs/skills/tiki-agent/SKILL.md`.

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
