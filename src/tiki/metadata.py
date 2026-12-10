"""Minimal layer identity and data-revision core for TIKI provenance.

Provides stable per-layer UUIDs and a monotonic data-revision counter stored
under ``layer.metadata['tiki']``. Visual-only changes (rename, visibility,
opacity, contrast, camera) must NOT bump ``revision``; scientifically
meaningful mutations (pixel edits, crop, in-place filter, calibration/axes
changes, data replacement, manual label painting) MUST bump ``revision``.
"""

from __future__ import annotations

import uuid
from typing import Any

SCHEMA_VERSION = 1


def ensure_identity(layer: Any) -> dict[str, Any]:
    """Ensure ``layer.metadata['tiki']`` has a stable ``layer_id`` and ``revision``."""
    meta = getattr(layer, 'metadata', None)
    if meta is None or not isinstance(meta, dict):
        meta = {}
        try:
            layer.metadata = meta
        except Exception:
            pass
    info = meta.get('tiki')
    if not isinstance(info, dict):
        info = {}
        meta['tiki'] = info
    info['schema_version'] = SCHEMA_VERSION
    if not isinstance(info.get('layer_id'), str) or not info['layer_id']:
        info['layer_id'] = uuid.uuid4().hex
    if not isinstance(info.get('revision'), int) or info['revision'] < 0:
        info['revision'] = 0
    if 'manually_modified' not in info:
        info['manually_modified'] = False
    return info


def get_layer_id(layer: Any) -> str:
    """Return the stable UUID for ``layer`` (creating one if missing)."""
    return str(ensure_identity(layer)['layer_id'])


def get_revision(layer: Any) -> int:
    """Return the current data revision number for ``layer``."""
    return int(ensure_identity(layer)['revision'])


def is_manually_modified(layer: Any) -> bool:
    """Return True if ``layer`` has been manually painted/edited."""
    return bool(ensure_identity(layer).get('manually_modified', False))


def bump_revision(layer: Any, *, manual: bool = False) -> int:
    """Increment ``layer``'s data revision and return the new revision number."""
    info = ensure_identity(layer)
    info['revision'] = int(info.get('revision', 0)) + 1
    if manual:
        info['manually_modified'] = True
    return int(info['revision'])


def layer_ref(layer: Any) -> dict[str, Any]:
    """Compact stable reference for provenance ledger events."""
    info = ensure_identity(layer)
    return {
        'layer_id': info['layer_id'],
        'name': str(getattr(layer, 'name', '')),
        'type': type(layer).__name__,
        'revision': int(info['revision']),
        'manually_modified': bool(info.get('manually_modified', False)),
    }
