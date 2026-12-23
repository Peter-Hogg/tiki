"""1-click local stdio MCP client configuration for desktop AI applications.

Supports Claude Desktop, Cursor, Antigravity, and VS Code across Linux, macOS,
and Windows. Uses 100% local ``stdio`` transport (zero open network ports) and
always creates a ``.bak`` backup before modifying an existing config file.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class McpClientSpec:
    client_id: str
    display_name: str
    root_key: str  # 'mcpServers', 'servers', or 'mcp_servers'
    config_format: str = 'json'  # 'json' or 'toml'
    include_stdio_type: bool = False
    restart_hint: str = 'Restart the app for TIKI to appear in its MCP tools.'


CLIENTS: tuple[McpClientSpec, ...] = (
    McpClientSpec(
        client_id='claude_desktop',
        display_name='Claude Desktop',
        root_key='mcpServers',
        restart_hint='Quit and reopen Claude Desktop for TIKI tools to appear.',
    ),
    McpClientSpec(
        client_id='codex',
        display_name='Codex',
        root_key='mcp_servers',
        config_format='toml',
        restart_hint='Start a new Codex session (or reload Codex) for TIKI tools to appear.',
    ),
    McpClientSpec(
        client_id='cursor',
        display_name='Cursor',
        root_key='mcpServers',
        restart_hint='Reload Cursor (or toggle MCP in Settings) to activate TIKI.',
    ),
    McpClientSpec(
        client_id='antigravity',
        display_name='Antigravity',
        root_key='mcpServers',
        restart_hint='Refresh MCP servers in Antigravity to activate TIKI.',
    ),
    McpClientSpec(
        client_id='vscode',
        display_name='VS Code',
        root_key='servers',
        include_stdio_type=True,
        restart_hint='Reload VS Code window to activate the TIKI MCP server.',
    ),
)

CLIENT_MAP: dict[str, McpClientSpec] = {c.client_id: c for c in CLIENTS}


def resolve_tiki_mcp_command() -> tuple[str, list[str]]:
    """Return ``(command, args)`` launching ``tiki.mcp_server`` from this exact environment."""
    exe = Path(sys.executable)
    exe_name = 'tiki-mcp.exe' if os.name == 'nt' else 'tiki-mcp'
    candidates = [exe.parent / exe_name]
    if os.name == 'nt':
        candidates.append(exe.parent / 'Scripts' / exe_name)
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate), []
    if os.name == 'nt' and exe.name.lower() == 'pythonw.exe':
        console_py = exe.parent / 'python.exe'
        if console_py.is_file():
            return str(console_py), ['-m', 'tiki.mcp_server']
    return str(exe), ['-m', 'tiki.mcp_server']


def build_server_entry(*, include_stdio_type: bool = False) -> dict[str, Any]:
    """Return the local stdio MCP server JSON entry for TIKI."""
    cmd, args = resolve_tiki_mcp_command()
    entry: dict[str, Any] = {'command': cmd}
    if args:
        entry['args'] = args
    else:
        entry['args'] = []
    if include_stdio_type:
        entry['type'] = 'stdio'
    return entry


def client_config_path(client_id: str, *, home: Path | None = None, platform: str | None = None) -> Path:
    """Return the standard user-level MCP config path for ``client_id`` on the current OS."""
    if client_id not in CLIENT_MAP:
        raise ValueError(f'Unknown MCP client {client_id!r}; expected one of {sorted(CLIENT_MAP)}')
    h = home if home is not None else Path.home()
    plat = platform or sys.platform

    if client_id == 'claude_desktop':
        if plat == 'darwin':
            return h / 'Library' / 'Application Support' / 'Claude' / 'claude_desktop_config.json'
        if plat.startswith('win'):
            appdata = Path(os.environ.get('APPDATA') or (h / 'AppData' / 'Roaming'))
            return appdata / 'Claude' / 'claude_desktop_config.json'
        return h / '.config' / 'Claude' / 'claude_desktop_config.json'

    if client_id == 'codex':
        codex_home = os.environ.get('CODEX_HOME')
        if codex_home and home is None:
            return Path(codex_home).expanduser() / 'config.toml'
        return h / '.codex' / 'config.toml'

    if client_id == 'cursor':
        return h / '.cursor' / 'mcp.json'

    if client_id == 'antigravity':
        return h / '.gemini' / 'antigravity' / 'mcp_config.json'

    if client_id == 'vscode':
        if plat == 'darwin':
            return h / 'Library' / 'Application Support' / 'Code' / 'User' / 'mcp.json'
        if plat.startswith('win'):
            appdata = Path(os.environ.get('APPDATA') or (h / 'AppData' / 'Roaming'))
            return appdata / 'Code' / 'User' / 'mcp.json'
        return h / '.config' / 'Code' / 'User' / 'mcp.json'

    raise ValueError(f'Unhandled client_id {client_id!r}')


def _read_config(path: Path, fmt: str) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding='utf-8').strip()
    if not raw:
        return {}
    if fmt == 'toml':
        data = tomllib.loads(raw)
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f'Existing config {path} is not a mapping/object')
    return data


def _toml_quote(s: str) -> str:
    return json.dumps(str(s))


def _strip_toml_section(text: str, section_header: str) -> str:
    """Remove a TOML table ``[section_header]`` (and its keys) while preserving all other comments/sections."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    skipping = False
    target_re = re.compile(rf'^\s*\[\s*{re.escape(section_header)}\s*\]\s*(?:#.*)?$')
    any_header_re = re.compile(r'^\s*\[.+\]\s*(?:#.*)?$')
    for line in lines:
        if target_re.match(line):
            skipping = True
            continue
        if skipping and any_header_re.match(line):
            skipping = False
        if not skipping:
            out.append(line)
    return ''.join(out)


def _format_toml_server_block(root_key: str, server_name: str, entry: dict[str, Any]) -> str:
    args_toml = ', '.join(_toml_quote(a) for a in (entry.get('args') or []))
    return (
        f'[{root_key}.{server_name}]\n'
        f'command = {_toml_quote(entry["command"])}\n'
        f'args = [{args_toml}]\n'
    )


def detect_clients(*, home: Path | None = None, platform: str | None = None) -> list[dict[str, Any]]:
    """Inspect all supported desktop MCP clients and report detection & configuration status."""
    out: list[dict[str, Any]] = []
    for spec in CLIENTS:
        cfg_path = client_config_path(spec.client_id, home=home, platform=platform)
        dir_exists = cfg_path.parent.exists()
        file_exists = cfg_path.is_file()
        configured = False
        parse_error = None
        if file_exists:
            try:
                data = _read_config(cfg_path, spec.config_format)
                section = data.get(spec.root_key)
                configured = isinstance(section, dict) and 'tiki' in section
            except Exception as exc:
                parse_error = str(exc)
        out.append({
            'client_id': spec.client_id,
            'display_name': spec.display_name,
            'config_path': str(cfg_path),
            'detected': bool(dir_exists or file_exists),
            'configured': configured,
            'parse_error': parse_error,
            'restart_hint': spec.restart_hint,
        })
    return out


def install_mcp_config(
    client_id: str,
    *,
    config_path: str | Path | None = None,
    server_name: str = 'tiki',
    home: Path | None = None,
    platform: str | None = None,
) -> dict[str, Any]:
    """Safely add/update the local stdio TIKI MCP entry in ``client_id``'s config file."""
    if client_id not in CLIENT_MAP:
        raise ValueError(f'Unknown MCP client {client_id!r}')
    spec = CLIENT_MAP[client_id]
    target = Path(config_path).expanduser() if config_path is not None else client_config_path(
        client_id, home=home, platform=platform
    )

    data = _read_config(target, spec.config_format)
    entry = build_server_entry(include_stdio_type=spec.include_stdio_type)

    backup_path: str | None = None
    if target.is_file():
        bak = target.with_name(target.name + '.bak')
        shutil.copy2(target, bak)
        backup_path = str(bak)

    if spec.config_format == 'toml':
        existing_txt = target.read_text(encoding='utf-8') if target.is_file() else ''
        cleaned = _strip_toml_section(existing_txt, f'{spec.root_key}.{server_name}').rstrip()
        block = _format_toml_server_block(spec.root_key, server_name, entry)
        new_txt = (cleaned + '\n\n' + block) if cleaned else block
        # Validate resulting TOML before writing atomically
        tomllib.loads(new_txt)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + '.tmp')
        tmp.write_text(new_txt, encoding='utf-8')
        os.replace(tmp, target)
    else:
        section = data.get(spec.root_key)
        if section is None:
            section = {}
            data[spec.root_key] = section
        if not isinstance(section, dict):
            raise ValueError(f'Expected {spec.root_key!r} in {target} to be a JSON object')
        section[server_name] = entry
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + '.tmp')
        tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, target)

    return {
        'installed': True,
        'client_id': spec.client_id,
        'display_name': spec.display_name,
        'config_path': str(target),
        'backup_path': backup_path,
        'entry': entry,
        'restart_hint': spec.restart_hint,
    }


def uninstall_mcp_config(
    client_id: str,
    *,
    config_path: str | Path | None = None,
    server_name: str = 'tiki',
    home: Path | None = None,
    platform: str | None = None,
) -> dict[str, Any]:
    """Remove TIKI's MCP entry from ``client_id``'s config file (preserving all other servers)."""
    if client_id not in CLIENT_MAP:
        raise ValueError(f'Unknown MCP client {client_id!r}')
    spec = CLIENT_MAP[client_id]
    target = Path(config_path).expanduser() if config_path is not None else client_config_path(
        client_id, home=home, platform=platform
    )
    if not target.is_file():
        return {'removed': False, 'client_id': spec.client_id, 'config_path': str(target)}

    data = _read_config(target, spec.config_format)
    section = data.get(spec.root_key)
    if not isinstance(section, dict) or server_name not in section:
        return {'removed': False, 'client_id': spec.client_id, 'config_path': str(target)}

    bak = target.with_name(target.name + '.bak')
    shutil.copy2(target, bak)
    if spec.config_format == 'toml':
        existing_txt = target.read_text(encoding='utf-8')
        new_txt = _strip_toml_section(existing_txt, f'{spec.root_key}.{server_name}').rstrip()
        new_txt = (new_txt + '\n') if new_txt else ''
        if new_txt.strip():
            tomllib.loads(new_txt)
        tmp = target.with_name(target.name + '.tmp')
        tmp.write_text(new_txt, encoding='utf-8')
        os.replace(tmp, target)
    else:
        del section[server_name]
        tmp = target.with_name(target.name + '.tmp')
        tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, target)
    return {
        'removed': True,
        'client_id': spec.client_id,
        'config_path': str(target),
        'backup_path': str(bak),
    }


def generic_mcp_snippet() -> str:
    """Return a copy-pasteable local stdio JSON snippet for any MCP-compatible desktop app."""
    return json.dumps({'mcpServers': {'tiki': build_server_entry(include_stdio_type=False)}}, indent=2)


def show_mcp_setup_dialog(parent=None) -> Any:
    """Open the 1-click local MCP Client Setup dialog."""
    from qtpy.QtWidgets import (
        QApplication,
        QDialog,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QMessageBox,
        QPlainTextEdit,
        QPushButton,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )

    from . import style

    dlg = QDialog(parent)
    dlg.setWindowTitle('TIKI — Setup Local MCP Client')
    dlg.resize(700, 440)
    style.apply(dlg)

    layout = QVBoxLayout(dlg)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(8)

    banner = QLabel(
        'Connect desktop AI apps to TIKI over 100% local stdio MCP — no network ports are opened '
        'and existing MCP configs are backed up (.bak) before editing.',
        dlg,
    )
    banner.setWordWrap(True)
    banner.setStyleSheet('color: #1f2937; font-size: 12px;')
    layout.addWidget(banner)

    table = QTableWidget(len(CLIENTS), 4, dlg)
    table.setHorizontalHeaderLabels(['Desktop AI App', 'Status', 'Config Path', 'Action'])
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
    table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
    table.setMaximumHeight(205)
    layout.addWidget(table)

    status_lbl = QLabel('', dlg)
    status_lbl.setWordWrap(True)
    status_lbl.setStyleSheet('color: #15803d; font-size: 11px;')
    layout.addWidget(status_lbl)

    layout.addWidget(QLabel('Generic local stdio JSON (for any other desktop MCP client):', dlg))
    snippet = QPlainTextEdit(dlg)
    snippet.setReadOnly(True)
    snippet.setPlainText(generic_mcp_snippet())
    snippet.setMaximumHeight(115)
    layout.addWidget(snippet)

    def _populate() -> None:
        infos = detect_clients()
        for row, info in enumerate(infos):
            cid = info['client_id']
            table.setItem(row, 0, QTableWidgetItem(info['display_name']))
            if info['parse_error']:
                st_txt = 'Config JSON error'
            elif info['configured']:
                st_txt = 'Configured ✓'
            elif info['detected']:
                st_txt = 'Detected'
            else:
                st_txt = 'Not found (can create)'
            table.setItem(row, 1, QTableWidgetItem(st_txt))
            table.setItem(row, 2, QTableWidgetItem(info['config_path']))

            cell = QWidget(table)
            clay = QHBoxLayout(cell)
            clay.setContentsMargins(2, 2, 2, 2)
            clay.setSpacing(4)
            btn_label = 'Reinstall' if info['configured'] else 'Install'
            inst_btn = QPushButton(btn_label, cell)

            def _do_install(_checked=False, client=cid):
                try:
                    res = install_mcp_config(client)
                    status_lbl.setStyleSheet('color: #15803d; font-size: 11px;')
                    status_lbl.setText(f"Configured {res['display_name']} ({res['config_path']}). {res['restart_hint']}")
                    _populate()
                except Exception as exc:
                    QMessageBox.warning(dlg, 'MCP Setup Error', str(exc))

            inst_btn.clicked.connect(_do_install)
            clay.addWidget(inst_btn)

            if info['configured']:
                rem_btn = QPushButton('Remove', cell)

                def _do_remove(_checked=False, client=cid):
                    try:
                        res = uninstall_mcp_config(client)
                        status_lbl.setStyleSheet('color: #6b7280; font-size: 11px;')
                        status_lbl.setText(f"Removed TIKI from {client} ({res['config_path']}).")
                        _populate()
                    except Exception as exc:
                        QMessageBox.warning(dlg, 'MCP Setup Error', str(exc))

                rem_btn.clicked.connect(_do_remove)
                clay.addWidget(rem_btn)
            table.setCellWidget(row, 3, cell)

    _populate()

    foot = QHBoxLayout()
    copy_btn = QPushButton('Copy Generic JSON', dlg)

    def _copy():
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(snippet.toPlainText())
            status_lbl.setStyleSheet('color: #1d4ed8; font-size: 11px;')
            status_lbl.setText('Copied local stdio MCP JSON snippet to clipboard.')

    copy_btn.clicked.connect(_copy)
    foot.addWidget(copy_btn)
    foot.addStretch(1)
    close_btn = QPushButton('Close', dlg)
    close_btn.clicked.connect(dlg.accept)
    foot.addWidget(close_btn)
    layout.addLayout(foot)

    dlg.exec_()
    return dlg
