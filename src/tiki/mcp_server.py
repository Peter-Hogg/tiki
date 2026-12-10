"""Zero-dependency stdio MCP server for driving a live TIKI session.

Run as ``tiki-mcp`` (or ``python -m tiki.mcp_server``). Each tool, resource,
and prompt request forwards over the user-only local socket to the running
TIKI GUI's Agent Bridge (``Plugins ▸ Agent Bridge`` or ``tiki --agent-bridge``).
"""

from __future__ import annotations

import csv
import io
import json
import sys
from typing import Any

from . import bridge

SERVER_NAME = 'tiki-mcp'
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    '2025-06-18',
    '2025-03-26',
    '2024-11-05',
)
DEFAULT_PROTOCOL_VERSION = '2024-11-05'


def negotiate_protocol_version(requested: Any) -> str:
    """Negotiate an MCP protocol version supported by this server."""
    if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS:
        return requested
    if requested is None or requested == '':
        return DEFAULT_PROTOCOL_VERSION
    return SUPPORTED_PROTOCOL_VERSIONS[0]

TOOLS: list[dict[str, Any]] = [
    {
        'name': 'tiki_state',
        'description': (
            'Inspect the live TIKI session: open napari windows, layers (names, types, '
            'shapes, dtypes, axes, physical scale/units, contrast, intensity percentiles/stats, '
            'label counts), ROI Manager entries, checkpoints, Results table summary, and Macro Recorder status.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'include_commands': {
                    'type': 'boolean',
                    'description': 'Also include menu commands, safe_api_methods, and auto-generated MacroAPI signatures.',
                    'default': False,
                },
                'include_stats': {
                    'type': 'boolean',
                    'description': 'Include fast per-plane intensity percentiles/stats for Image layers (default true).',
                    'default': True,
                },
            },
        },
    },
    {
        'name': 'tiki_snapshot',
        'description': (
            'Capture a visual PNG snapshot of an open TIKI napari window. Supports normal canvas view, '
            'crisp 1px label contours ("contours"), raw-vs-overlay split ("side_by_side"), '
            'Z/T stack contact sheet ("montage"), zoomed pixel crops (bbox / roi_index), and layer isolation.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'window': {
                    'type': ['string', 'integer', 'null'],
                    'description': 'Window title or index (omit for the active window).',
                },
                'mode': {
                    'type': 'string',
                    'enum': ['canvas', 'contours', 'side_by_side', 'montage'],
                    'description': 'Visual rendering mode (default "canvas").',
                    'default': 'canvas',
                },
                'bbox': {
                    'type': ['array', 'null'],
                    'items': {'type': 'integer'},
                    'description': 'Optional pixel crop [y0, x0, y1, x1] for inspecting boundaries at full resolution.',
                },
                'roi_index': {
                    'type': ['integer', 'null'],
                    'description': 'Optional ROI Manager index to automatically crop around (with 16px padding).',
                },
                'montage_slices': {
                    'type': 'integer',
                    'description': 'Number of evenly spaced Z/T slices when mode="montage" (default 6, max 16).',
                    'default': 6,
                },
                'layers': {
                    'type': ['array', 'null'],
                    'items': {'type': 'string'},
                    'description': 'Optional list of layer names to temporarily isolate for this snapshot.',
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
        'name': 'tiki_view',
        'description': (
            'Safe, read-only-compatible UI navigation: switch windows, scrub Z/T sliders, '
            'toggle 2D/3D display, adjust layer visibility/opacity/contrast/colormap, or reset view. '
            'Works without enabling Python execution.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'window': {'type': ['string', 'integer', 'null'], 'description': 'Window title or index to target/focus.'},
                'step': {
                    'type': ['array', 'null'],
                    'items': {'type': 'integer'},
                    'description': 'Full dims.current_step list of integer indices.',
                },
                'axis_step': {
                    'type': ['object', 'null'],
                    'description': 'Map of axis label to slice index, e.g. {"Z": 5, "T": 10}.',
                },
                'ndisplay': {'type': ['integer', 'null'], 'enum': [2, 3, None], 'description': '2 for 2D or 3 for 3D view.'},
                'layer': {'type': ['string', 'integer', 'null'], 'description': 'Layer name or index to adjust.'},
                'visible': {'type': ['boolean', 'null'], 'description': 'Set layer visibility.'},
                'opacity': {'type': ['number', 'null'], 'description': 'Set layer opacity (0.0 to 1.0).'},
                'contrast_limits': {
                    'type': ['array', 'null'],
                    'items': {'type': 'number'},
                    'description': 'Set [low, high] contrast limits on an Image layer.',
                },
                'auto_contrast': {'type': 'boolean', 'description': 'Auto-stretch contrast to [p1, p99].', 'default': False},
                'colormap': {'type': ['string', 'null'], 'description': 'Named TIKI LUT or napari colormap (e.g. "Fire", "gray").'},
                'reset_view': {'type': 'boolean', 'description': 'Reset camera zoom/pan.', 'default': False},
            },
        },
    },
    {
        'name': 'tiki_action',
        'description': (
            'Invoke a whitelisted TIKI MacroAPI operation (filter, threshold, z_project, analyze_particles, '
            'find_maxima, edge_detection, morphology_labels, voronoi, math, resize, set_lut, set_scale, etc.) '
            'without arbitrary Python execution. Works in "TIKI API Only" or "Full Python" permission mode, '
            'returns a state diff, and records a clean line in the Macro Recorder.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'method': {
                    'type': 'string',
                    'enum': list(bridge.SAFE_API_METHODS),
                    'description': 'MacroAPI method name to call.',
                },
                'params': {
                    'type': 'object',
                    'description': 'Keyword arguments to pass to tiki.<method>(**params).',
                    'default': {},
                },
                'record': {'type': 'boolean', 'default': True, 'description': 'Record into Macro Recorder (default true).'},
                'comment': {'type': ['string', 'null'], 'description': 'Optional comment recorded above this step.'},
                'timeout': {'type': 'number', 'default': 60.0, 'description': 'Timeout in seconds (default 60).'},
            },
            'required': ['method'],
        },
    },
    {
        'name': 'tiki_exec',
        'description': (
            'Execute Python code inside the live TIKI session with `tiki` (MacroAPI) and '
            '`np` (NumPy) pre-imported in a persistent session namespace. Changes appear '
            'immediately in the open napari windows, returns a state diff, and records '
            'successful calls in TIKI\'s Macro Recorder by default.'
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
                'timeout': {
                    'type': 'number',
                    'description': 'Timeout in seconds for long-running operations (default 60, max 300).',
                    'default': 60.0,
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
            'Read, edit, verify, open, or save TIKI\'s recorded Python macro. Use action="verify" '
            '(optionally with run=true) to syntax-check and run fresh-namespace execution against the session '
            '(restoring live windows, layers, ROIs, and Results afterward by default).'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {
                    'type': 'string',
                    'enum': ['get', 'append', 'replace', 'clear', 'verify', 'open_editor', 'save'],
                    'default': 'get',
                },
                'code': {
                    'type': ['string', 'null'],
                    'description': 'Macro Python source (for append, replace, verify, open_editor, or save).',
                },
                'path': {
                    'type': ['string', 'null'],
                    'description': 'Filename or path when action="save" (relative names save in TIKI macros folder).',
                },
                'run': {
                    'type': 'boolean',
                    'description': 'When action="verify", also execute the macro in a fresh empty namespace (default false).',
                    'default': False,
                },
                'restore': {
                    'type': 'boolean',
                    'description': (
                        'When action="verify" and run=true, snapshot and unconditionally restore live '
                        'windows, layers, ROIs, and Results afterward (default true).'
                    ),
                    'default': True,
                },
            },
        },
    },
    {
        'name': 'tiki_checkpoint',
        'description': (
            'Save or restore named snapshots of the active window\'s layers (or selected layers), ROIs, '
            'and Results table so you can branch, test alternative pipelines, and revert cleanly. '
            'Respects the user\'s Edit > Options > Memory / Limits budget and spills large arrays to temp disk.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {
                    'type': 'string',
                    'enum': ['save', 'restore', 'list', 'delete'],
                    'default': 'list',
                },
                'name': {'type': ['string', 'null'], 'description': 'Checkpoint name (required for save/restore/delete).'},
                'window': {'type': ['string', 'integer', 'null'], 'description': 'Target window title or index.'},
                'layers': {
                    'type': ['array', 'null'],
                    'items': {'type': 'string'},
                    'description': 'Optional subset of layer names to checkpoint (for action="save").',
                },
            },
        },
    },
    {
        'name': 'tiki_compare',
        'description': (
            'Quantitatively compare two Labels layers (object counts, area distributions, foreground IoU/Dice) '
            'or two Image layers (MAE, RMSE, max diff, Pearson r) on the current plane.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'layer_a': {'type': ['string', 'integer'], 'description': 'First layer name or index.'},
                'layer_b': {'type': ['string', 'integer'], 'description': 'Second layer name or index.'},
                'window': {'type': ['string', 'integer', 'null'], 'description': 'Window title or index.'},
            },
            'required': ['layer_a', 'layer_b'],
        },
    },
    {
        'name': 'tiki_ask_user',
        'description': (
            'Interactive human-in-the-loop handoff: prompt the user inside TIKI to choose an option, '
            'confirm a visual result, or draw/adjust ROIs before continuing.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'message': {'type': 'string', 'description': 'Question or instruction to show the user in TIKI.'},
                'choices': {
                    'type': ['array', 'null'],
                    'items': {'type': 'string'},
                    'description': 'Optional list of quick-choice buttons.',
                },
            },
            'required': ['message'],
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

RESOURCES: list[dict[str, Any]] = [
    {
        'uri': 'tiki://state',
        'name': 'Live TIKI Session State',
        'description': 'JSON snapshot of open windows, layers, intensity stats, ROIs, checkpoints, and Results summary.',
        'mimeType': 'application/json',
    },
    {
        'uri': 'tiki://macro',
        'name': 'Recorded Python Macro',
        'description': 'Current Python source in TIKI\'s Macro Recorder.',
        'mimeType': 'text/x-python',
    },
    {
        'uri': 'tiki://results.csv',
        'name': 'Results Table (CSV)',
        'description': 'Full TIKI Results table formatted as CSV.',
        'mimeType': 'text/csv',
    },
    {
        'uri': 'tiki://api',
        'name': 'TIKI MacroAPI & Ops Reference',
        'description': 'Auto-generated method signatures and descriptions for `tiki` (MacroAPI) and `tiki.ops`.',
        'mimeType': 'text/plain',
    },
]

PROMPTS: list[dict[str, Any]] = [
    {
        'name': 'segment_and_measure',
        'description': 'Inspect the active image, segment objects, visually verify boundaries, measure, and save a clean macro.',
        'arguments': [
            {'name': 'target', 'description': 'What to segment (e.g. "nuclei", "cells", "puncta")', 'required': False},
        ],
    },
    {
        'name': 'inspect_and_enhance',
        'description': 'Inspect axes, physical calibration, intensity stats, and adjust contrast/LUT/Z-slices for visual review.',
        'arguments': [],
    },
    {
        'name': 'colocalization_analysis',
        'description': 'Inspect multi-channel layers, compare/segment channels, check visual alignment, and record a reproducible macro.',
        'arguments': [],
    },
    {
        'name': 'cleanup_and_verify_macro',
        'description': 'Clean up exploratory steps in the Macro Recorder, verify in a fresh namespace, and open in TIKI\'s Macro Editor.',
        'arguments': [],
    },
]


def _server_version() -> str:
    try:
        from . import updates

        return updates.current_version()
    except Exception:
        return '0.1.0'


def _read_resource(
    uri: str,
    *,
    socket_name: str | None = None,
    client_name: str = 'tiki-mcp',
) -> dict[str, Any]:
    if uri == 'tiki://state':
        res = bridge.send_request('state', {'include_stats': True}, name=socket_name, client=client_name)
        return {'contents': [{'uri': uri, 'mimeType': 'application/json', 'text': json.dumps(res, indent=2)}]}
    if uri == 'tiki://macro':
        res = bridge.send_request('macro', {'action': 'get'}, name=socket_name, client=client_name)
        return {'contents': [{'uri': uri, 'mimeType': 'text/x-python', 'text': str(res.get('code', ''))}]}
    if uri == 'tiki://results.csv':
        res = bridge.send_request('results', {'action': 'get'}, name=socket_name, client=client_name)
        cols = list(res.get('columns') or [])
        rows = list(res.get('rows') or [])
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=cols, extrasaction='ignore')
        if cols:
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return {'contents': [{'uri': uri, 'mimeType': 'text/csv', 'text': buf.getvalue()}]}
    if uri == 'tiki://api':
        res = bridge.send_request('state', {'include_commands': True, 'include_stats': False}, name=socket_name, client=client_name)
        text = str(res.get('macro_api', ''))
        return {'contents': [{'uri': uri, 'mimeType': 'text/plain', 'text': text}]}
    raise ValueError(f'Unknown resource URI: {uri}')


def _get_prompt(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    args = arguments or {}
    if name == 'segment_and_measure':
        target = str(args.get('target') or 'objects of interest')
        text = (
            f'Segment and measure {target} in the active TIKI window:\n'
            '1. Call `tiki_state(include_commands=True)` to inspect axes, physical units, and intensity percentiles.\n'
            '2. Call `tiki_checkpoint(action="save", name="raw")` before modifying layers.\n'
            '3. Inspect the image with `tiki_snapshot()` (use `mode="montage"` if 3D/time-lapse).\n'
            '4. Prefer `tiki_action` (e.g. `filter`, `threshold`, `morphology_labels`, `analyze_particles`) or `tiki_exec`.\n'
            '5. Visually verify segmentation boundaries with `tiki_snapshot(mode="side_by_side")` and zoomed `bbox`/`roi_index` crops.\n'
            '6. If comparing two segmentation methods, use `tiki_compare` to report object counts and IoU/Dice.\n'
            '7. Clean up the recorded workflow with `tiki_macro(action="replace")`, verify with `tiki_macro(action="verify")`, '
            'and open it via `tiki_macro(action="open_editor")`.'
        )
        return {'description': f'Segment and measure {target}', 'messages': [{'role': 'user', 'content': {'type': 'text', 'text': text}}]}
    if name == 'inspect_and_enhance':
        text = (
            'Inspect the currently open TIKI image without modifying data:\n'
            '1. Call `tiki_state()` to check dimensions, axes, physical calibration, and intensity percentiles.\n'
            '2. Use `tiki_view` (auto_contrast, colormap, axis_step) to explore slices and optimize display.\n'
            '3. Capture `tiki_snapshot(mode="montage")` if multi-slice, or `tiki_snapshot()` if 2D, and summarize image quality, '
            'signal-to-noise, saturation, and recommended next analysis steps.'
        )
        return {'description': 'Inspect and enhance image display', 'messages': [{'role': 'user', 'content': {'type': 'text', 'text': text}}]}
    if name == 'colocalization_analysis':
        text = (
            'Analyze colocalization across channels in TIKI:\n'
            '1. Call `tiki_state(include_commands=True)` to list all open image layers/channels and their intensity stats.\n'
            '2. Visually inspect each channel using `tiki_snapshot(layers=[...])`.\n'
            '3. Use `tiki_compare` on paired image or segmented label layers to quantify Pearson r / IoU / Dice.\n'
            '4. Record a clean, reproducible macro and verify it with `tiki_macro(action="verify")`.'
        )
        return {'description': 'Colocalization analysis', 'messages': [{'role': 'user', 'content': {'type': 'text', 'text': text}}]}
    if name == 'cleanup_and_verify_macro':
        text = (
            'Clean up and verify the current TIKI macro:\n'
            '1. Read the recorded macro with `tiki_macro(action="get")`.\n'
            '2. Remove exploratory or failed steps, add clear comments, and replace via `tiki_macro(action="replace")`.\n'
            '3. Validate syntax and `tiki.*` calls with `tiki_macro(action="verify")`.\n'
            '4. Present the final script to the user with `tiki_macro(action="open_editor")`.'
        )
        return {'description': 'Clean up and verify recorded macro', 'messages': [{'role': 'user', 'content': {'type': 'text', 'text': text}}]}
    raise ValueError(f'Unknown prompt: {name}')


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
                {
                    'include_commands': bool(args.get('include_commands', False)),
                    'include_stats': bool(args.get('include_stats', True)),
                },
                name=socket_name,
                client=client_name,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_snapshot':
            res = bridge.send_request(
                'snapshot',
                {
                    'window': args.get('window'),
                    'mode': str(args.get('mode', 'canvas')),
                    'bbox': args.get('bbox'),
                    'roi_index': args.get('roi_index'),
                    'montage_slices': int(args.get('montage_slices', 6)),
                    'layers': args.get('layers'),
                    'max_size': int(args.get('max_size', 1024)),
                    'save_path': args.get('save_path'),
                },
                name=socket_name,
                client=client_name,
            )
            summary = f"Snapshot ({res.get('mode', 'canvas')}) of window {res.get('window')!r} ({res.get('width')}x{res.get('height')})"
            if res.get('path'):
                summary += f" saved to {res['path']}"
            return {
                'content': [
                    {'type': 'text', 'text': summary},
                    {'type': 'image', 'data': res['base64'], 'mimeType': res.get('mime_type', 'image/png')},
                ],
                'isError': False,
            }

        if name == 'tiki_view':
            params = {
                k: args[k]
                for k in (
                    'window',
                    'step',
                    'axis_step',
                    'ndisplay',
                    'layer',
                    'visible',
                    'opacity',
                    'contrast_limits',
                    'auto_contrast',
                    'colormap',
                    'reset_view',
                )
                if k in args and args[k] is not None
            }
            res = bridge.send_request('view', params, name=socket_name, client=client_name)
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_action':
            timeout = float(min(max(float(args.get('timeout', 60.0)), 1.0), 300.0))
            res = bridge.send_request(
                'action',
                {
                    'method': str(args.get('method', '')),
                    'params': args.get('params') or {},
                    'record': bool(args.get('record', True)),
                    'comment': args.get('comment'),
                },
                name=socket_name,
                client=client_name,
                timeout=timeout,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_exec':
            code = args.get('code')
            if not isinstance(code, str) or not code.strip():
                return {'content': [{'type': 'text', 'text': 'Error: "code" is required.'}], 'isError': True}
            timeout = float(min(max(float(args.get('timeout', 60.0)), 1.0), 300.0))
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
                timeout=timeout,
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
                    'run': bool(args.get('run', False)),
                    'restore': bool(args.get('restore', True)),
                },
                name=socket_name,
                client=client_name,
                timeout=120.0 if args.get('run') else 30.0,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_checkpoint':
            res = bridge.send_request(
                'checkpoint',
                {
                    'action': str(args.get('action', 'list')),
                    'name': args.get('name'),
                    'window': args.get('window'),
                    'layers': args.get('layers'),
                },
                name=socket_name,
                client=client_name,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_compare':
            res = bridge.send_request(
                'compare',
                {
                    'layer_a': args.get('layer_a'),
                    'layer_b': args.get('layer_b'),
                    'window': args.get('window'),
                },
                name=socket_name,
                client=client_name,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_ask_user':
            res = bridge.send_request(
                'ask_user',
                {
                    'message': str(args.get('message', '')),
                    'choices': args.get('choices'),
                },
                name=socket_name,
                client=client_name,
                timeout=300.0,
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

    client_name = (session_state or {}).get('client_name', 'tiki-mcp')

    if method == 'initialize':
        proto = negotiate_protocol_version(params.get('protocolVersion'))
        info = params.get('clientInfo')
        cname = (info.get('name') if isinstance(info, dict) else None) or 'tiki-mcp'
        if session_state is not None:
            session_state['client_name'] = str(cname)
        return {
            'jsonrpc': '2.0',
            'id': req_id,
            'result': {
                'protocolVersion': proto,
                'capabilities': {'tools': {}, 'resources': {}, 'prompts': {}},
                'serverInfo': {'name': SERVER_NAME, 'version': _server_version()},
                'instructions': (
                    'You are connected to a live TIKI (napari/ImageJ) microscopy session. '
                    'Start with tiki_state to inspect open windows, layers, physical units, and intensity percentiles. '
                    'Use tiki_view to navigate slices/contrast safely (read-only), and tiki_snapshot (canvas, contours, '
                    'side_by_side, montage, or bbox/roi_index crop) to visually verify images and segmentations. '
                    'Prefer tiki_action for standard MacroAPI operations and tiki_exec for custom numpy/scipy code; '
                    'use tiki_checkpoint and tiki_compare to branch and evaluate alternatives. '
                    'Clean up and verify the recorded workflow at the end with tiki_macro(action="replace" / "verify" / "open_editor").'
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
        result = _call_tool(str(tool_name), arguments, socket_name=socket_name, client_name=client_name)
        return {'jsonrpc': '2.0', 'id': req_id, 'result': result}

    if method == 'resources/list':
        return {'jsonrpc': '2.0', 'id': req_id, 'result': {'resources': RESOURCES}}

    if method == 'resources/read':
        uri = str(params.get('uri', ''))
        try:
            res = _read_resource(uri, socket_name=socket_name, client_name=client_name)
            return {'jsonrpc': '2.0', 'id': req_id, 'result': res}
        except Exception as exc:
            return {'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32602, 'message': str(exc)}}

    if method == 'prompts/list':
        return {'jsonrpc': '2.0', 'id': req_id, 'result': {'prompts': PROMPTS}}

    if method == 'prompts/get':
        prompt_name = str(params.get('name', ''))
        arguments = params.get('arguments') or {}
        try:
            res = _get_prompt(prompt_name, arguments)
            return {'jsonrpc': '2.0', 'id': req_id, 'result': res}
        except Exception as exc:
            return {'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32602, 'message': str(exc)}}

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
