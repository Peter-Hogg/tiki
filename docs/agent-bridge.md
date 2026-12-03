# AI Agent Bridge (MCP & Live Session API)

TIKI can expose a **live, opt-in local bridge** so AI agents (Antigravity,
Claude Desktop, Cursor, or your own scripts) can inspect open images, see the
napari canvas via snapshots, run Python analysis live on your screen, and
automatically record every successful step into a reproducible Python macro.

## Enabling the bridge

The bridge is **off by default** and binds only to a user-only local socket (no
network port is opened). Enable it in any of three ways:

- Click the **Agent** indicator pill on the right side of the TIKI toolbar
  (under **Help**).
- Toggle **Plugins → Agent Bridge (MCP / Live API)**.
- Launch TIKI from the command line with `--agent-bridge`:

```bash
tiki --sample --agent-bridge
```

### Toolbar status indicator

The pill on the right side of the toolbar shows live connection status and acts
as a one-click toggle:

- **Gray dot (`Agent`):** Bridge is off.
- **Light mint dot (`Agent`):** Bridge is listening and waiting for a client.
- **Green dot (`<Client>`):** An agent is actively connected (displays the
  agent's name, e.g. `Antigravity`, `Claude`, `tiki-mcp`, or `CLI`).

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

| Tool | What it does |
|---|---|
| `tiki_state` | Inspect open windows, layers (shapes, dtypes, axes, physical scale/units, contrast, label counts), ROI Manager entries, Results summary, and Macro Recorder status. |
| `tiki_snapshot` | Capture the active (or named) napari canvas as a PNG image so multimodal agents can visually check contrast, segmentations, and overlays. |
| `tiki_exec` | Run Python inside TIKI with `tiki` (`MacroAPI`) and `np` in a persistent session namespace. Changes appear live in napari, and successful steps are recorded in the Macro Recorder by default. |
| `tiki_results` | Read the full Results table (columns, physical units, rows, and Mean/SD/Min/Max summary) or clear it. |
| `tiki_macro` | Get, append, replace (clean up exploratory steps), clear, open in the **Macro Editor**, or save the recorded Python macro. |
| `tiki_undo` | Undo the last undoable action in TIKI (`Edit → Undo`). |

## Command-line client (`python -m tiki.bridge`)

You can also talk to a running TIKI session directly from a terminal:

```bash
python -m tiki.bridge ping
python -m tiki.bridge state
python -m tiki.bridge exec 'tiki.z_project("max")' --comment 'Max projection'
python -m tiki.bridge snapshot --out view.png
python -m tiki.bridge results get
python -m tiki.bridge macro open_editor
```

Pass `--socket <name>` (or set `TIKI_BRIDGE_SOCKET`) to target a specific TIKI
instance, and `--client <name>` to label your connection on the toolbar pill.

## Reproducible macros & safety

- **Clean macro recording:** Only successful `tiki_exec` calls are recorded into
  the Macro Recorder—failed trial-and-error attempts are skipped, and the agent
  can distill exploratory steps into a final script via `tiki_macro(action="replace")`.
- **Local & user-only:** The bridge uses `QLocalServer.UserAccessOption` on a
  per-user, per-display socket (`tiki-agent-<uid>-<display>`) and executes
  requests on the Qt main thread.
- **Zero extra dependencies:** Both `tiki.bridge` and `tiki.mcp_server` rely
  only on Qt and the Python standard library.
