"""Zero-dependency stdio MCP server for driving a live TIKI session.

Run as ``tiki-mcp`` (or ``python -m tiki.mcp_server``). Each tool, resource,
and prompt request forwards over the user-only local socket to the running
TIKI GUI's Agent Bridge (``Plugins ▸ Agent Bridge`` or ``tiki --agent-bridge``),
while scientific skill resources (``tiki://protocol``, ``tiki://skills/*``)
are served directly from TIKI's version-controlled local Markdown library.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from typing import Any

from . import bridge, interaction, memory, sampling, skills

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
            'Inspect the live TIKI session: open napari windows, layers (names, IDs, revisions, '
            'shapes, dtypes, axes, physical scale/units, channel names, lazy status, contrast, '
            'intensity percentiles/stats, label counts), ROIs, checkpoints, Results summary, '
            'Macro Recorder status, scientific autonomy mode/budgets, pending feedback count, '
            'and working memory counts.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'window': {
                    'type': ['string', 'integer', 'null'],
                    'description': 'Optional window title or index to inspect (reduces payload when many windows are open).',
                },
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
            'Capture a visual PNG snapshot or lazy-safe sampled contact sheet of an open TIKI window. '
            'Supports normal canvas ("canvas"), crisp 1px label contours ("contours"), raw-vs-overlay '
            '("side_by_side"), Z/T montage ("montage"), and budgeted sampling contact sheets ("sample") '
            'with numbered tiles and coordinate manifests. Pass tile_id from a previous sampled contact '
            'sheet to retrieve a full-resolution zoomed crop without materializing lazy stacks.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'window': {'type': ['string', 'integer', 'null'], 'description': 'Window title or index (omit for active window).'},
                'mode': {
                    'type': 'string',
                    'enum': ['canvas', 'contours', 'side_by_side', 'montage', 'sample'],
                    'description': 'Visual rendering mode (default "canvas").',
                    'default': 'canvas',
                },
                'bbox': {
                    'type': ['array', 'null'],
                    'items': {'type': 'integer'},
                    'description': 'Optional pixel crop [y0, x0, y1, x1] for full-resolution boundary inspection.',
                },
                'roi_index': {'type': ['integer', 'null'], 'description': 'Optional ROI Manager index to crop around.'},
                'tile_id': {
                    'type': ['string', 'null'],
                    'description': 'Tile ID from a prior mode="sample" response to fetch a full-resolution crop.',
                },
                'montage_slices': {'type': 'integer', 'description': 'Number of Z/T slices for mode="montage" (default 6, max 16).', 'default': 6},
                'layers': {'type': ['array', 'null'], 'items': {'type': 'string'}, 'description': 'Optional layer names to isolate.'},
                'strategy': {
                    'type': 'string',
                    'enum': list(sampling.SAMPLING_STRATEGIES),
                    'description': 'Sampling strategy when mode="sample" (default "uniform").',
                    'default': 'uniform',
                },
                'n_samples': {'type': 'integer', 'description': 'Number of tiles when mode="sample" (default 6, max 16).', 'default': 6},
                'tile_size': {'type': 'integer', 'description': 'Spatial tile size in pixels when mode="sample" (default 128).', 'default': 128},
                'seed': {'type': 'integer', 'description': 'Reproducible random seed for strategy="random" (default 42).', 'default': 42},
                'max_pixels': {'type': 'integer', 'description': 'Maximum total contact-sheet pixels when mode="sample" (default 1048576).', 'default': 1048576},
                'max_memory_mb': {'type': ['number', 'null'], 'description': 'Optional memory budget (MB) for lazy sampling.'},
                'max_duration_s': {'type': 'number', 'description': 'Maximum sampling duration in seconds (default 10).', 'default': 10.0},
                'compare_layers': {
                    'type': ['array', 'null'],
                    'items': {'type': 'string'},
                    'description': 'Two Labels layer names when strategy="segmentation_disagreements".',
                },
                'max_size': {'type': 'integer', 'description': 'Maximum output PNG width/height in pixels (default 1024).', 'default': 1024},
                'save_path': {'type': ['string', 'null'], 'description': 'Optional file path to save the PNG on disk.'},
            },
        },
    },
    {
        'name': 'tiki_view',
        'description': (
            'Safe, read-only-compatible UI navigation: switch windows, scrub Z/T sliders, '
            'toggle 2D/3D display, adjust layer visibility/opacity/contrast/colormap, or reset view.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'window': {'type': ['string', 'integer', 'null'], 'description': 'Window title or index to target/focus.'},
                'step': {'type': ['array', 'null'], 'items': {'type': 'integer'}, 'description': 'Full dims.current_step indices.'},
                'axis_step': {'type': ['object', 'null'], 'description': 'Map of axis label to slice index, e.g. {"Z": 5, "T": 10}.'},
                'ndisplay': {'type': ['integer', 'null'], 'enum': [2, 3, None], 'description': '2 for 2D or 3 for 3D view.'},
                'layer': {'type': ['string', 'integer', 'null'], 'description': 'Layer name or index to adjust.'},
                'visible': {'type': ['boolean', 'null'], 'description': 'Set layer visibility.'},
                'opacity': {'type': ['number', 'null'], 'description': 'Set layer opacity (0.0 to 1.0).'},
                'contrast_limits': {'type': ['array', 'null'], 'items': {'type': 'number'}, 'description': 'Set [low, high] contrast limits.'},
                'auto_contrast': {'type': 'boolean', 'description': 'Auto-stretch contrast to [p1, p99].', 'default': False},
                'colormap': {'type': ['string', 'null'], 'description': 'Named TIKI LUT or napari colormap.'},
                'reset_view': {'type': 'boolean', 'description': 'Reset camera zoom/pan.', 'default': False},
            },
        },
    },
    {
        'name': 'tiki_action',
        'description': (
            'Invoke a whitelisted TIKI MacroAPI operation (filter, auto_threshold, watershed, fill_holes, '
            'clear_border_labels, split_channels, threshold, z_project, analyze_particles, find_maxima, '
            'edge_detection, morphology_labels, voronoi, math, resize, set_lut, set_scale, activate, etc.) '
            'without arbitrary Python execution. Pass either a single `method`+`params` OR a multi-step '
            '`steps` pipeline (executed atomically in one turn with automatic rollback on error). '
            'Returns a state diff, active_revision, and records clean macro lines.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'method': {'type': ['string', 'null'], 'enum': list(bridge.SAFE_API_METHODS) + [None], 'description': 'Single MacroAPI method name (omit if using `steps`).'},
                'params': {'type': 'object', 'description': 'Keyword arguments for tiki.<method>(**params).', 'default': {}},
                'steps': {
                    'type': ['array', 'null'],
                    'items': {
                        'type': 'object',
                        'properties': {
                            'method': {'type': 'string', 'enum': list(bridge.SAFE_API_METHODS)},
                            'params': {'type': 'object', 'default': {}},
                            'window': {'type': ['string', 'integer', 'null']},
                            'comment': {'type': ['string', 'null']},
                        },
                        'required': ['method'],
                    },
                    'description': 'Optional multi-step safe pipeline executed in one round-trip with automatic rollback on error.',
                },
                'rollback_on_error': {'type': 'boolean', 'default': True, 'description': 'Automatically restore pre-pipeline state if a step fails (default true).'},
                'keep_intermediates': {'type': 'boolean', 'default': True, 'description': 'Set false in `steps` mode to remove intermediate layers and keep only the final output layer.'},
                'output_name': {'type': ['string', 'null'], 'description': 'Optional clean name for the final output layer produced by `steps`.'},
                'replace_output': {'type': 'boolean', 'default': False, 'description': 'When output_name already exists, update that layer in place instead of creating a duplicate.'},
                'window': {'type': ['string', 'integer', 'null'], 'description': 'Explicit target window title or index (prevents wrong-window edits).'},
                'expected_revision': {'type': ['integer', 'null'], 'description': 'Optional optimistic-concurrency revision guard (raises STALE_REVISION on mismatch).'},
                'record': {'type': 'boolean', 'default': True, 'description': 'Record into Macro Recorder (default true).'},
                'comment': {'type': ['string', 'null'], 'description': 'Optional comment recorded above this step.'},
                'approved_request_id': {'type': ['string', 'null'], 'description': 'Completed human approval request_id (required in Assistant autonomy mode).'},
                'timeout': {'type': 'number', 'default': 60.0, 'description': 'Timeout in seconds (default 60).'},
            },
        },
    },
    {
        'name': 'tiki_exec',
        'description': (
            'Execute Python code inside the live TIKI session with `tiki` (MacroAPI) and `np` (NumPy) '
            'in a persistent session namespace. Prefer tiki_action for standard operations. '
            'Automatically rolls back partial mutations on error when rollback_on_error=True.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'code': {'type': 'string', 'description': 'Python code to execute using `tiki`.'},
                'window': {'type': ['string', 'integer', 'null'], 'description': 'Explicit target window title or index.'},
                'expected_revision': {'type': ['integer', 'null'], 'description': 'Optional revision guard (raises STALE_REVISION if active layer changed).'},
                'rollback_on_error': {'type': 'boolean', 'default': False, 'description': 'Set true to restore pre-exec layers/ROIs/Results automatically if Python raises halfway through.'},
                'record': {'type': 'boolean', 'description': 'Record snippet in Macro Recorder if it succeeds.', 'default': True},
                'comment': {'type': ['string', 'null'], 'description': 'Optional comment recorded above this step.'},
                'reset_namespace': {'type': 'boolean', 'description': 'Clear persisted variables first.', 'default': False},
                'approved_request_id': {'type': ['string', 'null'], 'description': 'Completed human approval request_id (required in Assistant autonomy mode).'},
                'timeout': {'type': 'number', 'description': 'Timeout in seconds (default 60, max 300).', 'default': 60.0},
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
                'action': {'type': 'string', 'enum': ['get', 'clear'], 'default': 'get'},
            },
        },
    },
    {
        'name': 'tiki_macro',
        'description': (
            'Manage TIKI\'s recorded Python macro and reproducible workflow lifecycle: '
            'read/edit/save/open_editor, AST & clean-room verify, fresh-state replay with output comparison '
            '("replay"), provenance manifest ("manifest"), draft Methods text ("draft_methods"), '
            'non-replayable manual-edit audit ("manual_interventions"), executable Python export '
            '("export_python"), and analysis branching ("branches", "create_branch", "switch_branch").'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {
                    'type': 'string',
                    'enum': [
                        'get', 'append', 'replace', 'clear', 'verify', 'open_editor', 'save',
                        'distill', 'manifest', 'draft_methods', 'manual_interventions',
                        'export_python', 'export_bundle', 'replay', 'batch_run',
                        'branches', 'create_branch', 'switch_branch',
                    ],
                    'default': 'get',
                },
                'code': {'type': ['string', 'null'], 'description': 'Macro Python source.'},
                'path': {'type': ['string', 'null'], 'description': 'File or folder path for save, manifest, export_python, or export_bundle.'},
                'run': {'type': 'boolean', 'description': 'Also execute in a fresh namespace when action="verify".', 'default': False},
                'restore': {'type': 'boolean', 'description': 'Restore live state after verify run (default true).', 'default': True},
                'apply': {'type': 'boolean', 'description': 'When action="distill", replace the Macro Recorder with the distilled clean script.', 'default': False},
                'preserve_windows': {'type': ['boolean', 'null'], 'description': 'When action="distill", force emitting or omitting tiki.activate(...) calls.'},
                'run_replay': {'type': 'boolean', 'description': 'When action="export_bundle", also run fresh replay verification and save replay_verification.json.', 'default': False},
                'input_dir': {'type': ['string', 'null'], 'description': 'Input folder for action="batch_run".'},
                'output_dir': {'type': ['string', 'null'], 'description': 'Output folder for action="batch_run" (saves results.csv and optional TIFFs).'},
                'pattern': {'type': 'string', 'default': '*', 'description': 'Filename glob pattern for action="batch_run".'},
                'recursive': {'type': 'boolean', 'default': False, 'description': 'Recurse into subfolders for action="batch_run".'},
                'auto_save': {'type': 'boolean', 'default': False, 'description': 'Auto-save processed active layer TIFFs during action="batch_run".'},
                'approved_request_id': {'type': ['string', 'null'], 'description': 'Completed human approval request_id (required before batch_run in Assistant/Collaborative autonomy modes).'},
                'allow_manual_caveat': {'type': 'boolean', 'default': False, 'description': 'Acknowledge non-replayable manual edits before action="batch_run".'},
                'branch_name': {'type': ['string', 'null'], 'description': 'Branch name for create_branch / switch_branch.'},
                'checkpoint_name': {'type': ['string', 'null'], 'description': 'Baseline checkpoint name for replay or branch.'},
                'description': {'type': 'string', 'default': '', 'description': 'Branch description.'},
                'seeds': {'type': ['object', 'null'], 'description': 'Random seeds recorded in provenance/methods.'},
                'parameters': {'type': ['object', 'null'], 'description': 'Accepted workflow parameters recorded in manifest.'},
            },
        },
    },
    {
        'name': 'tiki_checkpoint',
        'description': (
            'Save or restore named snapshots of layers, ROIs, and Results to branch and revert cleanly '
            'while respecting configured RAM and disk-spill budgets.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {'type': 'string', 'enum': ['save', 'restore', 'list', 'delete'], 'default': 'list'},
                'name': {'type': ['string', 'null'], 'description': 'Checkpoint name.'},
                'window': {'type': ['string', 'integer', 'null'], 'description': 'Target window title or index.'},
                'layers': {'type': ['array', 'null'], 'items': {'type': 'string'}, 'description': 'Optional layer subset to checkpoint.'},
            },
        },
    },
    {
        'name': 'tiki_compare',
        'description': (
            'Quantitatively compare two Labels layers (counts, area distributions, pixel IoU/Dice, '
            'one-to-one instance F1, split/merge errors, boundary F1) or two Image layers (MAE, RMSE, Pearson r). '
            'Inter-layer agreement is explicitly distinguished from ground-truth accuracy.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'layer_a': {'type': ['string', 'integer'], 'description': 'First layer name or index.'},
                'layer_b': {'type': ['string', 'integer'], 'description': 'Second layer name or index.'},
                'window': {'type': ['string', 'integer', 'null'], 'description': 'Window title or index.'},
                'include_instance_metrics': {'type': 'boolean', 'default': True, 'description': 'Include Hungarian instance F1, split/merge, and boundary F1.'},
                'reference_is_ground_truth': {'type': 'boolean', 'default': False, 'description': 'Set true ONLY if layer_b is verified ground truth.'},
            },
            'required': ['layer_a', 'layer_b'],
        },
    },
    {
        'name': 'tiki_request_annotation',
        'description': (
            'Request structured visual, object-level, or biological input from the scientist in TIKI '
            'without blocking Qt: representative points, ROIs, background/artefact regions, mask corrections, '
            'per-object classification (request_type="classify_objects" with optional labels_layer/label_ids), '
            'boundary review, batch approval, or clarifying biological assumptions. Supports async request_id '
            '(wait=false, default) or bounded QEventLoop waiting; timeouts NEVER count as approval.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'request_type': {'type': 'string', 'enum': list(interaction.REQUEST_TYPES), 'default': 'points'},
                'prompt': {'type': 'string', 'description': 'Concise scientific request shown to the user.'},
                'window': {'type': ['string', 'integer', 'null'], 'description': 'Target window title or index.'},
                'layer': {'type': ['string', 'integer', 'null'], 'description': 'Target layer name or index.'},
                'labels_layer': {'type': ['string', 'integer', 'null'], 'description': 'Labels layer for request_type="classify_objects".'},
                'label_ids': {'type': ['array', 'null'], 'items': {'type': 'integer'}, 'description': 'Optional object IDs to classify (omit for active-learning uncertain selection).'},
                'compare_layer': {'type': ['string', 'integer', 'null'], 'description': 'Optional second candidate Labels layer to prioritize disagreement objects.'},
                'max_objects': {'type': 'integer', 'default': 12, 'description': 'Max objects selected when active-learning prioritization runs (default 12).'},
                'bbox': {'type': ['array', 'null'], 'items': {'type': 'integer'}, 'description': 'Optional focus bounding box [y0, x0, y1, x1] highlighted on canvas.'},
                'axis_step': {'type': ['object', 'null'], 'description': 'Optional Z/T slice target e.g. {"Z": 5, "T": 2} to navigate to before annotating.'},
                'auto_arm': {'type': 'boolean', 'default': True, 'description': 'Automatically create/select a color-coded napari annotation layer & drawing tool (default true).'},
                'categories': {
                    'type': ['array', 'null'],
                    'items': {'type': 'string', 'enum': list(interaction.ANNOTATION_CATEGORIES)},
                    'description': 'Allowed structured annotation categories.',
                },
                'choices': {'type': ['array', 'null'], 'items': {'type': 'string'}, 'description': 'Optional structured choice options.'},
                'analysis_step': {'type': 'string', 'default': '', 'description': 'Relevant workflow step label.'},
                'wait': {'type': 'boolean', 'default': False, 'description': 'If false (recommended), return request_id immediately; poll with tiki_get_feedback.'},
                'timeout_s': {'type': 'number', 'default': 30.0, 'description': 'Bounded wait duration when wait=true.'},
            },
            'required': ['prompt'],
        },
    },
    {
        'name': 'tiki_review_candidates',
        'description': (
            'Open an interactive side-by-side candidate comparison window with synchronized zoom/pan, '
            'adjustable overlay opacity, disagreement map, object count summaries, ranking, accept, '
            'and reject-all controls without duplicating large image arrays.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'candidates': {
                    'type': 'array',
                    'minItems': 2,
                    'items': {
                        'type': 'object',
                        'properties': {
                            'layer': {'type': 'string', 'description': 'Candidate layer name.'},
                            'label': {'type': 'string', 'description': 'Human-readable candidate label.'},
                            'window': {'type': ['string', 'integer', 'null']},
                            'parameters': {'type': 'object'},
                            'provenance': {'type': 'object'},
                        },
                        'required': ['layer'],
                    },
                    'description': 'List of 2+ candidate layers and their parameter/provenance metadata.',
                },
                'prompt': {'type': 'string', 'default': 'Compare candidate results and select or rank the best biological fit.'},
                'window': {'type': ['string', 'integer', 'null']},
                'source_layer': {'type': ['string', 'null'], 'description': 'Raw source image layer for underlay.'},
                'analysis_step': {'type': 'string', 'default': ''},
                'wait': {'type': 'boolean', 'default': False},
                'timeout_s': {'type': 'number', 'default': 30.0},
            },
            'required': ['candidates'],
        },
    },
    {
        'name': 'tiki_get_feedback',
        'description': (
            'Retrieve status and structured results of human feedback requests and persistent annotations '
            '(accessible even after agent disconnect/reconnect), including automatic stale-revision checks, '
            'optional intensity/threshold summary (summarize_intensities=true), and standard exports '
            '(export_path + export_format="geojson"|"csv"|"labels_tiff").'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'request_id': {'type': ['string', 'null'], 'description': 'Specific request ID to query (omit to list all).'},
                'status': {'type': ['string', 'null'], 'enum': [*interaction.REQUEST_STATUSES, None]},
                'category': {'type': ['string', 'null'], 'enum': [*interaction.ANNOTATION_CATEGORIES, None]},
                'layer_id': {'type': ['string', 'null'], 'description': 'Filter annotations by stable layer UUID.'},
                'summarize_intensities': {'type': 'boolean', 'default': False, 'description': 'Include foreground/background intensity stats and suggested threshold.'},
                'export_path': {'type': ['string', 'null'], 'description': 'Optional output file path to export annotations.'},
                'export_format': {'type': 'string', 'enum': ['geojson', 'csv', 'labels_tiff'], 'default': 'geojson'},
            },
        },
    },
    {
        'name': 'tiki_validate_contract',
        'description': (
            'Validate a machine-checkable scientific contract (JSON/YAML spec, file path, or built-in template) '
            'against the live session. Separates hard computational requirements, scientific assumptions, '
            'diagnostic warnings, and biological expectations requiring human review.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {'type': 'string', 'enum': ['validate', 'templates'], 'default': 'validate'},
                'contract': {
                    'type': ['object', 'string', 'null'],
                    'description': 'Contract dict, JSON/YAML text, file path, or built-in template name (e.g. "nuclear_segmentation").',
                },
                'window': {'type': ['string', 'integer', 'null']},
                'input_layer': {'type': ['string', 'integer', 'null']},
                'output_layer': {'type': ['string', 'integer', 'null']},
            },
        },
    },
    {
        'name': 'tiki_memory',
        'description': (
            'Read or update persistent scientific working memory (objectives, confirmed metadata, biological context, '
            'hypotheses, accepted assumptions/parameters, rejected approaches, manual corrections, uncertainties). '
            'Enforces strict provenance: agent-inferred entries cannot silently become human-confirmed facts.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {'type': 'string', 'enum': ['summary', 'get', 'add', 'confirm', 'markdown', 'export'], 'default': 'summary'},
                'category': {'type': ['string', 'null'], 'enum': [*memory.MEMORY_CATEGORIES, None]},
                'content': {'type': ['string', 'null'], 'description': 'Concise statement to record (for action="add").'},
                'origin': {'type': 'string', 'enum': list(memory.MEMORY_ORIGINS), 'default': 'agent_inferred'},
                'evidence': {'type': 'string', 'default': '', 'description': 'Supporting evidence or measurement reference.'},
                'entry_id': {'type': ['string', 'null'], 'description': 'Entry ID (for action="confirm").'},
                'layer_name': {'type': ['string', 'null']},
                'feedback_request_id': {'type': ['string', 'null'], 'description': 'Completed human feedback request ID backing confirmation.'},
                'supersedes': {'type': ['string', 'null'], 'description': 'Prior entry_id superseded by this entry.'},
                'data': {'type': ['object', 'null']},
                'export_path': {'type': ['string', 'null']},
            },
        },
    },
    {
        'name': 'tiki_explore_parameters',
        'description': (
            'Run budgeted parameter exploration (grid, seeded random, or explicit candidates) with intermediate '
            'result caching on a representative region or plane, returning a quantitative comparison table '
            '(ground-truth instance metrics or explicitly labeled proxy diagnostics), optional held-out validation, '
            'and a numbered candidate gallery PNG.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'operation': {
                    'type': 'string',
                    'enum': ['threshold_segmentation', 'tophat_threshold', 'dog_puncta'],
                    'default': 'threshold_segmentation',
                },
                'strategy': {'type': 'string', 'enum': ['grid', 'random', 'explicit'], 'default': 'grid'},
                'param_space': {'type': ['object', 'null'], 'description': 'Parameter grid or {min, max} ranges.'},
                'explicit_candidates': {'type': ['array', 'null'], 'items': {'type': 'object'}},
                'window': {'type': ['string', 'integer', 'null']},
                'image_layer': {'type': ['string', 'integer', 'null']},
                'reference_layer': {'type': ['string', 'integer', 'null'], 'description': 'Optional ground-truth Labels layer.'},
                'bbox': {'type': ['array', 'null'], 'items': {'type': 'integer'}, 'description': 'Optimization crop [y0, x0, y1, x1].'},
                'val_bbox': {'type': ['array', 'null'], 'items': {'type': 'integer'}, 'description': 'Held-out validation crop [y0, x0, y1, x1].'},
                'max_candidates': {'type': 'integer', 'default': 12},
                'max_runtime_s': {'type': 'number', 'default': 30.0},
                'max_memory_mb': {'type': ['number', 'null']},
                'seed': {'type': 'integer', 'default': 42},
                'add_top_k_layers': {'type': 'integer', 'default': 0, 'description': 'Optionally add top-k candidate Labels layers to napari for review.'},
                'include_gallery': {'type': 'boolean', 'default': True},
                'approved_request_id': {'type': ['string', 'null'], 'description': 'Approval request_id when adding layers in Assistant autonomy mode.'},
            },
        },
    },
    {
        'name': 'tiki_ask_user',
        'description': (
            'Simple synchronous prompt to the user inside TIKI (prefer tiki_request_annotation for '
            'non-blocking structured spatial annotations, reviews, and approvals).'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'message': {'type': 'string', 'description': 'Question or instruction to show the user in TIKI.'},
                'choices': {'type': ['array', 'null'], 'items': {'type': 'string'}, 'description': 'Optional quick-choice buttons.'},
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

BASE_RESOURCES: list[dict[str, Any]] = [
    {
        'uri': 'tiki://state',
        'name': 'Live TIKI Session State',
        'description': 'JSON snapshot of open windows, layers, intensity stats, ROIs, checkpoints, autonomy, and Results summary.',
        'mimeType': 'application/json',
    },
    {
        'uri': 'tiki://macro',
        'name': 'Recorded Python Macro',
        'description': "Current Python source in TIKI's Macro Recorder.",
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
    {
        'uri': 'tiki://protocol',
        'name': 'Scientific Microscopy Agent Protocol',
        'description': 'Concise 11-step scientific bioimage analysis protocol for TIKI agents.',
        'mimeType': 'text/markdown',
    },
    {
        'uri': 'tiki://skills',
        'name': 'Scientific Microscopy Skills Index',
        'description': 'Index of on-demand domain skills (fluorescence, segmentation, puncta, colocalization, calcium, voltage, QC, large data, statistics, reproducibility).',
        'mimeType': 'application/json',
    },
    {
        'uri': 'tiki://memory',
        'name': 'Persistent Scientific Working Memory',
        'description': 'Distilled scientific working memory (objectives, metadata, assumptions, rejected approaches, uncertainties).',
        'mimeType': 'application/json',
    },
    {
        'uri': 'tiki://feedback',
        'name': 'Persistent Human Feedback & Annotations',
        'description': 'Structured annotations, object reviews, and candidate comparison decisions persisted across disconnects.',
        'mimeType': 'application/json',
    },
    {
        'uri': 'tiki://workflow/manifest',
        'name': 'Reproducible Workflow Manifest',
        'description': 'Structured manifest separating activity history, accepted executable workflow, and scientific provenance.',
        'mimeType': 'application/json',
    },
]


def list_resources() -> list[dict[str, Any]]:
    """Return static resources plus on-demand scientific skill resources."""
    out = list(BASE_RESOURCES)
    for sk in skills.list_skills():
        out.append({
            'uri': f'tiki://skills/{sk.slug}',
            'name': f'Skill: {sk.title}',
            'description': sk.summary,
            'mimeType': 'text/markdown',
        })
    return out


# Keep RESOURCES attribute for backwards compatibility with existing callers/tests
RESOURCES: list[dict[str, Any]] = list_resources()

PROMPTS: list[dict[str, Any]] = [
    {
        'name': 'scientific_protocol',
        'description': 'Load the concise default scientific microscopy analysis protocol for TIKI.',
        'arguments': [],
    },
    {
        'name': 'load_skill',
        'description': 'Load a specific domain microscopy skill (e.g. nuclear-cellular-segmentation, colocalization, calcium-imaging).',
        'arguments': [
            {'name': 'slug', 'description': 'Skill slug from tiki://skills', 'required': True},
        ],
    },
    {
        'name': 'segment_and_measure',
        'description': 'Inspect the active image, explore & compare candidates, visually verify boundaries, validate contract, measure, and verify replay.',
        'arguments': [
            {'name': 'target', 'description': 'What to segment (e.g. "nuclei", "cells", "puncta")', 'required': False},
        ],
    },
    {
        'name': 'compare_segmentation_candidates',
        'description': 'Explore parameter candidates on a representative region and launch interactive side-by-side candidate review.',
        'arguments': [
            {'name': 'target', 'description': 'Biological structure being segmented', 'required': False},
        ],
    },
    {
        'name': 'inspect_and_enhance',
        'description': 'Inspect axes, physical calibration, intensity stats, and QC sampling without modifying raw observations.',
        'arguments': [],
    },
    {
        'name': 'colocalization_analysis',
        'description': 'Inspect multi-channel layers, check saturation & alignment, evaluate colocalization, and verify reproducibility.',
        'arguments': [],
    },
    {
        'name': 'cleanup_and_verify_macro',
        'description': 'Clean up exploratory steps in the Macro Recorder, verify fresh replay, and export provenance.',
        'arguments': [],
    },
    {
        'name': 'validate_and_export_workflow',
        'description': 'Validate scientific contracts, check manual interventions, verify fresh replay, and draft Methods text.',
        'arguments': [
            {'name': 'contract', 'description': 'Contract template name (e.g. nuclear_segmentation)', 'required': False},
        ],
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
    if uri == 'tiki://protocol':
        return {'contents': [{'uri': uri, 'mimeType': 'text/markdown', 'text': skills.DEFAULT_SCIENTIFIC_PROTOCOL}]}
    if uri == 'tiki://skills':
        idx = [s.to_dict() for s in skills.list_skills()]
        return {'contents': [{'uri': uri, 'mimeType': 'application/json', 'text': json.dumps(idx, indent=2)}]}
    if uri.startswith('tiki://skills/'):
        slug = uri[len('tiki://skills/') :].strip()
        _info, text = skills.get_skill(slug)
        return {'contents': [{'uri': uri, 'mimeType': 'text/markdown', 'text': text}]}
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
    if uri == 'tiki://memory':
        res = bridge.send_request('memory', {'action': 'summary'}, name=socket_name, client=client_name)
        return {'contents': [{'uri': uri, 'mimeType': 'application/json', 'text': json.dumps(res, indent=2)}]}
    if uri == 'tiki://feedback':
        res = bridge.send_request('get_feedback', {}, name=socket_name, client=client_name)
        return {'contents': [{'uri': uri, 'mimeType': 'application/json', 'text': json.dumps(res, indent=2)}]}
    if uri == 'tiki://workflow/manifest':
        res = bridge.send_request('workflow', {'action': 'manifest'}, name=socket_name, client=client_name)
        return {'contents': [{'uri': uri, 'mimeType': 'application/json', 'text': json.dumps(res, indent=2)}]}
    raise ValueError(f'Unknown resource URI: {uri}')


def _get_prompt(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    args = arguments or {}
    if name == 'scientific_protocol':
        return {
            'description': 'TIKI default scientific microscopy analysis protocol',
            'messages': [{'role': 'user', 'content': {'type': 'text', 'text': skills.DEFAULT_SCIENTIFIC_PROTOCOL}}],
        }
    if name == 'load_skill':
        slug = str(args.get('slug') or 'general-microscopy')
        info, text = skills.get_skill(slug)
        return {
            'description': f'Skill: {info.title}',
            'messages': [{'role': 'user', 'content': {'type': 'text', 'text': text}}],
        }
    if name == 'segment_and_measure':
        target = str(args.get('target') or 'objects of interest')
        text = (
            f'Segment and measure {target} in the active TIKI window:\n'
            '1. Call `tiki_state()` and `tiki_memory(action="summary")` to inspect axes, physical units, saturation, and prior context.\n'
            '2. Load `tiki://skills/nuclear-cellular-segmentation` (or relevant skill) if needed.\n'
            '3. Save a baseline checkpoint (`tiki_checkpoint(action="save", name="raw")`) to preserve original observations.\n'
            '4. Sample representative & difficult regions (`tiki_snapshot(mode="sample", strategy="random")` and `"high_variance"`).\n'
            '5. Explore 2–3 candidate pipelines (`tiki_explore_parameters`) and present top options for visual review (`tiki_review_candidates`).\n'
            '6. Validate the scientific contract (`tiki_validate_contract(contract="nuclear_segmentation")`).\n'
            '7. Clean up the macro, verify fresh replay (`tiki_macro(action="replay")`), and log accepted parameters in `tiki_memory`.'
        )
        return {'description': f'Segment and measure {target}', 'messages': [{'role': 'user', 'content': {'type': 'text', 'text': text}}]}
    if name == 'compare_segmentation_candidates':
        target = str(args.get('target') or 'structures of interest')
        text = (
            f'Compare segmentation candidates for {target}:\n'
            '1. Save checkpoint "raw" and inspect a representative crop via `tiki_snapshot(mode="sample")`.\n'
            '2. Run `tiki_explore_parameters(add_top_k_layers=3)` to generate top candidate Labels layers with parameters recorded.\n'
            '3. Launch `tiki_review_candidates` so the scientist can compare overlays side-by-side with difference maps and select/rank or reject all.\n'
            '4. Record the accepted candidate and rejected approaches in `tiki_memory`.'
        )
        return {'description': f'Compare segmentation candidates for {target}', 'messages': [{'role': 'user', 'content': {'type': 'text', 'text': text}}]}
    if name == 'inspect_and_enhance':
        text = (
            'Inspect the currently open TIKI image without modifying raw data:\n'
            '1. Call `tiki_state()` to check dimensions, axes, physical calibration, lazy status, and intensity percentiles.\n'
            '2. Use `tiki_view` (auto_contrast, colormap, axis_step) to explore slices safely.\n'
            '3. Use `tiki_snapshot(mode="sample", strategy="random")` and `"high_variance"` (or `"z_montage"`/`"t_montage"`) to screen quality and artefacts.\n'
            '4. Report QC findings, missing calibration/axes, and recommended next steps.'
        )
        return {'description': 'Inspect and enhance image display', 'messages': [{'role': 'user', 'content': {'type': 'text', 'text': text}}]}
    if name == 'colocalization_analysis':
        text = (
            'Analyze colocalization across channels in TIKI:\n'
            '1. Read `tiki://skills/colocalization` and call `tiki_state()` to confirm channel names, saturation, and calibration.\n'
            '2. Visually inspect each channel separately and overlaid via `tiki_snapshot(layers=[...])`.\n'
            '3. Restrict correlation to biologically relevant ROIs and report Pearson r / Manders / Costes assumptions explicitly.\n'
            '4. Validate with `tiki_validate_contract(contract="colocalization")` and verify macro replay.'
        )
        return {'description': 'Colocalization analysis', 'messages': [{'role': 'user', 'content': {'type': 'text', 'text': text}}]}
    if name == 'cleanup_and_verify_macro':
        text = (
            'Clean up and verify the current TIKI macro:\n'
            '1. Read the recorded macro with `tiki_macro(action="get")` and inspect manual interventions via `tiki_macro(action="manual_interventions")`.\n'
            '2. Replace exploratory steps with a clean, commented script via `tiki_macro(action="replace")`.\n'
            '3. Verify fresh replay via `tiki_macro(action="replay")` (or `tiki_macro(action="verify", run=True)`).\n'
            '4. Present the final script with `tiki_macro(action="open_editor")`.'
        )
        return {'description': 'Clean up and verify recorded macro', 'messages': [{'role': 'user', 'content': {'type': 'text', 'text': text}}]}
    if name == 'validate_and_export_workflow':
        contract = str(args.get('contract') or 'nuclear_segmentation')
        text = (
            f'Validate and export reproducible workflow (contract={contract!r}):\n'
            f'1. Run `tiki_validate_contract(contract={contract!r})` and resolve any hard failures or pending human reviews.\n'
            '2. Run `tiki_macro(action="manual_interventions")` and `tiki_macro(action="replay")`.\n'
            '3. Generate provenance manifest (`tiki_macro(action="manifest")`) and draft Methods (`tiki_macro(action="draft_methods")`).'
        )
        return {'description': 'Validate and export workflow', 'messages': [{'role': 'user', 'content': {'type': 'text', 'text': text}}]}
    raise ValueError(f'Unknown prompt: {name}')


def _format_error_result(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, bridge.BridgeError) and getattr(exc, 'structured', None):
        payload = {'error': str(exc), 'error_detail': exc.structured}
        return {'content': [{'type': 'text', 'text': json.dumps(payload, indent=2)}], 'isError': True}
    if isinstance(exc, bridge.BridgeError):
        return {'content': [{'type': 'text', 'text': str(exc)}], 'isError': True}
    return {'content': [{'type': 'text', 'text': f'{type(exc).__name__}: {exc}'}], 'isError': True}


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
            state_params: dict[str, Any] = {
                'include_commands': bool(args.get('include_commands', False)),
                'include_stats': bool(args.get('include_stats', True)),
            }
            if args.get('window') is not None:
                state_params['window'] = args['window']
            res = bridge.send_request(
                'state',
                state_params,
                name=socket_name,
                client=client_name,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_snapshot':
            params: dict[str, Any] = {
                'window': args.get('window'),
                'mode': str(args.get('mode', 'canvas')),
                'bbox': args.get('bbox'),
                'roi_index': args.get('roi_index'),
                'montage_slices': int(args.get('montage_slices', 6)),
                'layers': args.get('layers'),
                'max_size': int(args.get('max_size', 1024)),
                'save_path': args.get('save_path'),
            }
            for opt_key in (
                'strategy',
                'n_samples',
                'tile_size',
                'seed',
                'max_pixels',
                'max_memory_mb',
                'max_duration_s',
                'compare_layers',
                'tile_id',
            ):
                if opt_key in args and args[opt_key] is not None:
                    params[opt_key] = args[opt_key]
            res = bridge.send_request('snapshot', params, name=socket_name, client=client_name)
            meta_copy = {k: v for k, v in res.items() if k != 'base64'}
            if res.get('mode') in ('sample', 'tile_crop'):
                summary = json.dumps(meta_copy, indent=2)
            else:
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
                    'window', 'step', 'axis_step', 'ndisplay', 'layer',
                    'visible', 'opacity', 'contrast_limits', 'auto_contrast',
                    'colormap', 'reset_view',
                )
                if k in args and args[k] is not None
            }
            res = bridge.send_request('view', params, name=socket_name, client=client_name)
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_action':
            timeout = float(min(max(float(args.get('timeout', 60.0)), 1.0), 300.0))
            payload: dict[str, Any] = {
                'params': args.get('params') or {},
                'record': bool(args.get('record', True)),
                'comment': args.get('comment'),
                'rollback_on_error': bool(args.get('rollback_on_error', False)),
            }
            if args.get('method') is not None:
                payload['method'] = str(args['method'])
            if args.get('steps') is not None:
                payload['steps'] = args['steps']
            for opt_k in ('approved_request_id', 'window', 'expected_revision', 'keep_intermediates', 'output_name', 'replace_output'):
                if args.get(opt_k) is not None:
                    payload[opt_k] = args[opt_k]
            res = bridge.send_request(
                'action',
                payload,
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
            payload = {
                'code': code,
                'record': bool(args.get('record', True)),
                'comment': args.get('comment'),
                'reset_namespace': bool(args.get('reset_namespace', False)),
                'rollback_on_error': bool(args.get('rollback_on_error', False)),
            }
            for opt_k in ('approved_request_id', 'window', 'expected_revision', 'keep_intermediates', 'output_name', 'replace_output'):
                if args.get(opt_k) is not None:
                    payload[opt_k] = args[opt_k]
            res = bridge.send_request(
                'exec',
                payload,
                name=socket_name,
                client=client_name,
                timeout=timeout,
            )
            return {
                'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}],
                'isError': not bool(res.get('ok', False)),
            }

        if name == 'tiki_results':
            res = bridge.send_request('results', {'action': str(args.get('action', 'get'))}, name=socket_name, client=client_name)
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_macro':
            act = str(args.get('action', 'get'))
            params = {
                'action': act,
                'code': args.get('code'),
                'path': args.get('path'),
                'run': bool(args.get('run', False)),
                'restore': bool(args.get('restore', True)),
            }
            for k in (
                'branch_name', 'checkpoint_name', 'description', 'seeds', 'parameters',
                'apply', 'run_replay', 'preserve_windows',
                'input_dir', 'output_dir', 'pattern', 'recursive', 'auto_save',
                'approved_request_id', 'allow_manual_caveat',
            ):
                if k in args and args[k] is not None:
                    params[k] = args[k]
            res = bridge.send_request(
                'macro',
                params,
                name=socket_name,
                client=client_name,
                timeout=300.0 if act == 'batch_run' else (120.0 if (args.get('run') or act in ('replay', 'export_bundle')) else 30.0),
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
                    'include_instance_metrics': bool(args.get('include_instance_metrics', True)),
                    'reference_is_ground_truth': bool(args.get('reference_is_ground_truth', False)),
                },
                name=socket_name,
                client=client_name,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_request_annotation':
            wait_s = float(args.get('timeout_s', 30.0)) if args.get('wait') else 30.0
            res = bridge.send_request(
                'request_annotation',
                {
                    k: args[k]
                    for k in (
                        'request_type', 'prompt', 'window', 'layer', 'labels_layer', 'label_ids',
                        'compare_layer', 'max_objects', 'bbox', 'axis_step', 'auto_arm',
                        'categories', 'choices', 'analysis_step', 'wait', 'timeout_s', 'metadata',
                    )
                    if k in args and args[k] is not None
                },
                name=socket_name,
                client=client_name,
                timeout=max(30.0, wait_s + 15.0),
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_review_objects':
            wait_s = float(args.get('timeout_s', 30.0)) if args.get('wait') else 30.0
            res = bridge.send_request(
                'review_objects',
                {
                    k: args[k]
                    for k in ('prompt', 'labels_layer', 'label_ids', 'window', 'categories', 'analysis_step', 'wait', 'timeout_s')
                    if k in args and args[k] is not None
                },
                name=socket_name,
                client=client_name,
                timeout=max(30.0, wait_s + 15.0),
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_review_candidates':
            wait_s = float(args.get('timeout_s', 30.0)) if args.get('wait') else 30.0
            res = bridge.send_request(
                'review_candidates',
                {
                    k: args[k]
                    for k in ('candidates', 'prompt', 'window', 'source_layer', 'analysis_step', 'wait', 'timeout_s')
                    if k in args and args[k] is not None
                },
                name=socket_name,
                client=client_name,
                timeout=max(30.0, wait_s + 15.0),
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_get_feedback':
            res = bridge.send_request(
                'get_feedback',
                {
                    k: args[k]
                    for k in (
                        'request_id', 'status', 'category', 'layer_id',
                        'summarize_intensities', 'export_path', 'export_format',
                    )
                    if k in args and args[k] is not None
                },
                name=socket_name,
                client=client_name,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_validate_contract':
            res = bridge.send_request(
                'validate_contract',
                {
                    k: args[k]
                    for k in ('action', 'contract', 'window', 'input_layer', 'output_layer')
                    if k in args and args[k] is not None
                },
                name=socket_name,
                client=client_name,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_memory':
            res = bridge.send_request(
                'memory',
                {
                    k: args[k]
                    for k in (
                        'action', 'category', 'content', 'origin', 'evidence',
                        'entry_id', 'layer_name', 'feedback_request_id',
                        'supersedes', 'data', 'export_path',
                    )
                    if k in args and args[k] is not None
                },
                name=socket_name,
                client=client_name,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_explore_parameters':
            rt = float(args.get('max_runtime_s', 30.0))
            res = bridge.send_request(
                'explore_parameters',
                {
                    k: args[k]
                    for k in (
                        'operation', 'strategy', 'param_space', 'explicit_candidates',
                        'window', 'image_layer', 'reference_layer', 'bbox', 'val_bbox',
                        'max_candidates', 'max_runtime_s', 'max_memory_mb', 'seed',
                        'add_top_k_layers', 'include_gallery', 'approved_request_id',
                    )
                    if k in args and args[k] is not None
                },
                name=socket_name,
                client=client_name,
                timeout=max(60.0, rt + 30.0),
            )
            gallery_b64 = res.pop('gallery_base64', None)
            content: list[dict[str, Any]] = [{'type': 'text', 'text': json.dumps(res, indent=2)}]
            if gallery_b64:
                content.append({'type': 'image', 'data': gallery_b64, 'mimeType': 'image/png'})
            return {'content': content, 'isError': False}

        if name == 'tiki_workflow':
            act = str(args.get('action', 'manifest'))
            res = bridge.send_request(
                'workflow',
                {
                    k: args[k]
                    for k in ('action', 'code', 'path', 'branch_name', 'checkpoint_name', 'description', 'seeds', 'parameters')
                    if k in args and args[k] is not None
                },
                name=socket_name,
                client=client_name,
                timeout=120.0 if act == 'replay' else 30.0,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_ask_user':
            res = bridge.send_request(
                'ask_user',
                {'message': str(args.get('message', '')), 'choices': args.get('choices')},
                name=socket_name,
                client=client_name,
                timeout=300.0,
            )
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        if name == 'tiki_undo':
            res = bridge.send_request('undo', name=socket_name, client=client_name)
            return {'content': [{'type': 'text', 'text': json.dumps(res, indent=2)}], 'isError': False}

        return {'content': [{'type': 'text', 'text': f'Unknown tool: {name}'}], 'isError': True}
    except Exception as exc:
        return _format_error_result(exc)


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
                    'You are connected to a live TIKI (napari/ImageJ) scientific microscopy session. '
                    'Inspect dimensionality, physical calibration, channels, and lazy status first via tiki_state() '
                    'and recover prior decisions via tiki_memory(action="summary"). '
                    'Load domain microscopy guidance on demand from MCP resources tiki://skills and tiki://skills/<slug> '
                    '(or tiki://protocol). Do not ask unnecessary questions for routine unambiguous actions; '
                    'clarify consequential biological assumptions via tiki_request_annotation. '
                    'Preserve original data (save checkpoints before branching), sample large datasets lazily with '
                    'tiki_snapshot(mode="sample"), explore/compare candidates with tiki_explore_parameters and '
                    'tiki_review_candidates, validate scientific contracts with tiki_validate_contract, and verify '
                    'fresh replay / provenance via tiki_macro(action="replay" | "manifest" | "draft_methods").'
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
        return {'jsonrpc': '2.0', 'id': req_id, 'result': {'resources': list_resources()}}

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
