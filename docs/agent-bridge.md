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
- **Orange dot (`Agent`):** Bridge is on and listening for a client.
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

## Security & Threat Model

```{warning}
**Enabling Python execution (`tiki_exec`) grants full user-level code execution.**
Code executed through `tiki_exec` runs inside TIKI's Python process with the same
filesystem, network, and OS permissions as your user account (identical to running
a local Python script or TIKI macro).
```

### Realistic threats to keep in mind
- **Prompt injection:** If an AI agent connected to TIKI reads untrusted content
  (such as a malicious filename, image metadata header, macro comment, or external
  web page), that content could attempt to steer the agent into calling `tiki_exec`
  with unintended Python code.
- **Same-user local processes:** While the bridge is enabled, any process running
  under your OS user account that can read `~/.config/tiki/bridge_*.token` could
  send requests to the local socket. Turn the bridge **off** (click the toolbar
  pill until it turns gray) when you are not actively using an agent.

### Built-in safeguards
- **Opt-in by default:** The bridge never listens until you explicitly enable it
  (toolbar pill, **Plugins → Agent Bridge**, or `--agent-bridge`).
- **Local, user-only socket:** Uses `QLocalServer.UserAccessOption` on a per-user,
  per-display local socket (`tiki-agent-<uid>-<display>`)—no TCP port is opened
  and other OS users cannot connect.
- **Per-session bearer token (`0600`):** Every time the bridge starts, it
  generates a fresh 256-bit random token written to a user-only (`0600`) file in
  `~/.config/tiki/` and deleted on stop. Every RPC request must present this
  token; `tiki-mcp` and `python -m tiki.bridge` read it automatically.
- **Read-only until approved:** By default, the bridge allows read-only
  inspection (`tiki_state`, `tiki_snapshot`, `tiki_results`) and prompts with a
  confirmation dialog the first time an agent requests `tiki_exec` (you can also
  toggle **Plugins → Allow Agent Python Execution** manually at any time).
- **Clean, auditable macro recording:** Only successful `tiki_exec` calls are
  recorded into the Macro Recorder—failed attempts are skipped, and you can
  inspect every line executed.
- **Zero extra dependencies:** Both `tiki.bridge` and `tiki.mcp_server` rely
  only on Qt and the Python standard library.
