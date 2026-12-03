"""Zero-dependency stdio MCP server for driving a live TIKI session.

Run as ``tiki-mcp`` (or ``python -m tiki.mcp_server``). Each tool call forwards
over the user-only local socket to the running TIKI GUI's Agent Bridge
(``Plugins ▸ Agent Bridge`` or ``tiki --agent-bridge``).
"""

from __future__ import annotations

import json
import sys
from typing import Any

from . import bridge

SERVER_NAME = 'tiki-mcp'
DEFAULT_PROTOCOL_VERSION = '2024-11-05'

TOOLS: list[dict[str, Any]] = [
    {
        'name': 'tiki_state',
        'description': (
            'Inspect the live TIKI session: open napari windows, layers (names, types, '
            'shapes, dtypes, axes, physical scale/units, contrast, label counts), '
            'ROI Manager entries, Results table summary, and Macro Recorder status.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'include_commands': {
                    'type': 'boolean',
                    'description': 'Also include available menu command names and MacroAPI reference.',
                    'default': False,
                },
            },
        },
    },
    {
        'name': 'tiki_snapshot',
        'description': (
            'Capture the current visual view of an open TIKI napari window as a PNG image '
            'so you can inspect image contrast, segmentations, labels, and overlays.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'window': {
                    'type': ['string', 'integer', 'null'],
                    'description': 'Window title or index (omit for the active window).',
                },
                'max_size': {
                    'type': 'integer',
                    'description': 'Maximum width/height in pixels (default 1024).',
                    'default': 1024,
                },
                'save_path': {
                    'type': ['string', 'null'],
                    'description': 'Optional file path to also save the PNG on disk.',
                },
            },
        },
    },
    {
        'name': 'tiki_exec',
        'description': (
            'Execute Python code inside the live TIKI session with `tiki` (MacroAPI) and '
            '`np` (NumPy) pre-imported in a persistent session namespace. Changes appear '
            'immediately in the open napari windows. Successful calls are recorded in '
            'TIKI\'s Macro Recorder by default so the user gets a reproducible macro.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'code': {
                    'type': 'string',
                    'description': 'Python code to execute using `tiki` (e.g. `tiki.filter("gaussian", sigma=1.5)`).',
                },
                'record': {
                    'type': 'boolean',
                    'description': 'Record this snippet in the Macro Recorder if it succeeds (default true).',
                    'default': True,
                },
                'comment': {
                    'type': ['string', 'null'],
                    'description': 'Optional comment recorded above this step in the macro.',
                },
                'reset_namespace': {
                    'type': 'boolean',
                    'description': 'Clear persisted Python variables before running (default false).',
                    'default': False,
                },
            },
            'required': ['code'],
        },
    },
    {
        'name': 'tiki_results',
        'description': 'Read the full TIKI Results table (columns, physical units, rows, and summary stats) or clear it.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {
                    'type': 'string',
                    'enum': ['get', 'clear'],
                    'default': 'get',
                },
            },
        },
    },
    {
        'name': 'tiki_macro',
        'description': (
            'Read or manage TIKI\'s recorded Python macro: get current code, replace it '
            'with a cleaned-up final script, append steps, clear it, open it in TIKI\'s '
            'Macro Editor for the user, or save it to the macros folder.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {
                    'type': 'string',
                    'enum': ['get', 'append', 'replace', 'clear', 'open_editor', 'save'],
                    'default': 'get',
                },
                'code': {
                    'type': ['string', 'null'],
                    'description': 'Macro Python source (for append, replace, open_editor, or save).',
                },
                'path': {
                    'type': ['string', 'null'],
                    'description': 'Filename or path when action="save" (relative names save in TIKI macros folder).',
                },
            },
        },
    },
    {
        'name': 'tiki_undo',
        'description': 'Undo the last undoable action in TIKI (e.g. added processing layer, crop, or label paint).',
        'inputSchema': {
            'type': 'object',
            'properties': {},
        },
    },
]


def _server_version() -> str:
    try:
        from . import updates

        return updates.current_version()
    except Exception:
        return '0.1.0'


def _call_tool(
    name: str,
    arguments: dict[str, Any] | None,
    *,
    socket_name: str | None = None,
    client_name: str = 'tiki-mcp',
) -> dict[str, Any]:
    args = arguments or {}
    try:
        if name == 'tiki_state':
            res = bridge.send_request(
                'state',
                {'include_commands': bool(args.get('include_commands', False))},
                name=socket_name,
                client=client_name,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_snapshot':
            res = bridge.send_request(
                'snapshot',
                {
                    'window': args.get('window'),
                    'max_size': int(args.get('max_size', 1024)),
                    'save_path': args.get('save_path'),
                },
                name=socket_name,
                client=client_name,
            )
            summary = f"Snapshot of window {res.get('window')!r} ({res.get('width')}x{res.get('height')})"
            if res.get('path'):
                summary += f" saved to {res['path']}"
            return {
                'content': [
                    {'type': 'text', 'text': summary},
                    {'type': 'image', 'data': res['base64'], 'mimeType': res.get('mime_type', 'image/png')},
                ],
                'isError': False,
            }

        if name == 'tiki_exec':
            code = args.get('code')
            if not isinstance(code, str) or not code.strip():
                return {'content': [{'type': 'text', 'text': 'Error: "code" is required.'}], 'isError': True}
            res = bridge.send_request(
                'exec',
                {
                    'code': code,
                    'record': bool(args.get('record', True)),
                    'comment': args.get('comment'),
                    'reset_namespace': bool(args.get('reset_namespace', False)),
                },
                name=socket_name,
                client=client_name,
            )
            return {
                'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}],
                'isError': not bool(res.get('ok', False)),
            }

        if name == 'tiki_results':
            res = bridge.send_request(
                'results',
                {'action': str(args.get('action', 'get'))},
                name=socket_name,
                client=client_name,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_macro':
            res = bridge.send_request(
                'macro',
                {
                    'action': str(args.get('action', 'get')),
                    'code': args.get('code'),
                    'path': args.get('path'),
                },
                name=socket_name,
                client=client_name,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_undo':
            res = bridge.send_request('undo', name=socket_name, client=client_name)
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        return {'content': [{'type': 'text', 'text': f'Unknown tool: {name}'}], 'isError': True}
    except bridge.BridgeError as exc:
        return {'content': [{'type': 'text', 'text': str(exc)}], 'isError': True}
    except Exception as exc:
        return {'content': [{'type': 'text', 'text': f'{type(exc).__name__}: {exc}'}], 'isError': True}


def handle_jsonrpc_message(
    msg: dict[str, Any],
    *,
    socket_name: str | None = None,
    session_state: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Process one MCP JSON-RPC 2.0 message; return response dict or None for notifications."""
    if not isinstance(msg, dict):
        return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'Invalid Request'}}

    method = msg.get('method')
    req_id = msg.get('id')
    params = msg.get('params') or {}

    # JSON-RPC notifications have no 'id' and must not receive a response.
    if 'id' not in msg or req_id is None and method and method.startswith('notifications/'):
        return None

    if method == 'initialize':
        proto = params.get('protocolVersion') or DEFAULT_PROTOCOL_VERSION
        info = params.get('clientInfo')
        client_name = (info.get('name') if isinstance(info, dict) else None) or 'tiki-mcp'
        if session_state is not None:
            session_state['client_name'] = str(client_name)
        return {
            'jsonrpc': '2.0',
            'id': req_id,
            'result': {
                'protocolVersion': proto,
                'capabilities': {'tools': {}},
                'serverInfo': {'name': SERVER_NAME, 'version': _server_version()},
                'instructions': (
                    'You are connected to a live TIKI (napari/ImageJ) microscopy session. '
                    'Call tiki_state first to inspect open windows and layers, use tiki_snapshot '
                    'to visually inspect images and segmentations, and run analysis via tiki_exec '
                    '(using the `tiki` MacroAPI and `np`). Clean up the recorded workflow at the '
                    'end with tiki_macro(action="replace" / "open_editor") so the user keeps a '
                    'reproducible Python macro.'
                ),
            },
        }

    if method == 'ping':
        return {'jsonrpc': '2.0', 'id': req_id, 'result': {}}

    if method == 'tools/list':
        return {'jsonrpc': '2.0', 'id': req_id, 'result': {'tools': TOOLS}}

    if method == 'tools/call':
        tool_name = params.get('name', '')
        arguments = params.get('arguments') or {}
        client_name = (session_state or {}).get('client_name', 'tiki-mcp')
        result = _call_tool(str(tool_name), arguments, socket_name=socket_name, client_name=client_name)
        return {'jsonrpc': '2.0', 'id': req_id, 'result': result}

    return {
        'jsonrpc': '2.0',
        'id': req_id,
        'error': {'code': -32601, 'message': f'Method not found: {method}'},
    }


def serve_stdio(
    stdin=None,
    stdout=None,
    *,
    socket_name: str | None = None,
) -> int:
    """Run the stdio JSON-RPC loop until EOF."""
    inp = stdin or sys.stdin
    out = stdout or sys.stdout
    state: dict[str, Any] = {'client_name': 'tiki-mcp'}
    for raw_line in inp:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': f'Parse error: {exc}'}}
        else:
            resp = handle_jsonrpc_message(msg, socket_name=socket_name, session_state=state)
        if resp is not None:
            out.write(json.dumps(resp) + '\n')
            out.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog='tiki-mcp',
        description='Stdio MCP server connecting AI agents to a live TIKI session.',
    )
    parser.add_argument('--socket', default=None, help='override TIKI Agent Bridge socket name')
    args = parser.parse_args(argv)
    return serve_stdio(socket_name=args.socket)


if __name__ == '__main__':
    raise SystemExit(main())
