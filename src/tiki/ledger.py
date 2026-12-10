"""Append-only, crash-tolerant JSONL provenance ledger for TIKI sessions.

Records both human GUI actions and AI agent bridge actions using a single
unified event schema with stable ``layer_id`` and ``revision`` references.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

LEDGER_SCHEMA_VERSION = 1
DEFAULT_RETENTION_SESSIONS = 50
_MAX_STRING_LEN = 512
_SECRET_KEYS = frozenset({
    'token',
    'secret',
    'password',
    'api_key',
    'apikey',
    'authorization',
    'auth',
    'bearer',
    'credential',
    'credentials',
})


def ledger_dir() -> Path:
    cfg = Path(os.environ.get('TIKI_CONFIG_DIR') or (Path.home() / '.config' / 'tiki'))
    return cfg / 'ledger'


def _sanitize_value(val: Any, *, _depth: int = 0) -> Any:
    """Convert to compact JSON-safe form; redact secrets and hash/truncate large blobs."""
    if _depth > 6:
        return '<max-depth>'
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, (bytes, bytearray, memoryview)):
        raw = bytes(val)
        return {
            'type': 'bytes_ref',
            'bytes': len(raw),
            'sha256': hashlib.sha256(raw).hexdigest(),
        }
    if isinstance(val, str):
        if len(val) > _MAX_STRING_LEN:
            return {
                'type': 'text_ref',
                'length': len(val),
                'sha256': hashlib.sha256(val.encode('utf-8', errors='replace')).hexdigest(),
                'preview': val[:160],
            }
        return val
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in val.items():
            ks = str(k)
            if ks.lower() in _SECRET_KEYS or 'token' in ks.lower() or 'secret' in ks.lower():
                continue
            # Never embed raw PNG/base64 image payloads
            if ks.lower() in ('png_base64', 'image_base64', 'data_base64'):
                if isinstance(v, str):
                    out[ks] = {
                        'type': 'blob_ref',
                        'length': len(v),
                        'sha256': hashlib.sha256(v.encode('utf-8', errors='replace')).hexdigest(),
                    }
                continue
            out[ks] = _sanitize_value(v, _depth=_depth + 1)
        return out
    if isinstance(val, (list, tuple)):
        if len(val) > 64:
            return {
                'type': 'sequence_ref',
                'length': len(val),
                'head': [_sanitize_value(x, _depth=_depth + 1) for x in val[:8]],
            }
        return [_sanitize_value(x, _depth=_depth + 1) for x in val]
    # Avoid embedding numpy/dask arrays
    if hasattr(val, 'shape') and hasattr(val, 'dtype'):
        return {
            'type': 'array_ref',
            'shape': [int(s) for s in val.shape],
            'dtype': str(val.dtype),
        }
    s = str(val)
    return _sanitize_value(s, _depth=_depth + 1)


def read_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], int]:
    """Read a JSONL ledger file, skipping any partial/corrupt lines (e.g. after a crash).

    Returns ``(events, skipped_corrupt_count)``.
    """
    p = Path(path)
    if not p.exists():
        return [], 0
    events: list[dict[str, Any]] = []
    skipped = 0
    with p.open('r', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except ValueError:
                skipped += 1
                continue
            if isinstance(obj, dict):
                events.append(obj)
            else:
                skipped += 1
    return events, skipped


def prune_old_sessions(
    directory: Path | None = None,
    *,
    keep: int = DEFAULT_RETENTION_SESSIONS,
    exclude: Path | None = None,
) -> list[Path]:
    """Delete oldest session JSONL files beyond ``keep`` (never deleting ``exclude``)."""
    d = directory or ledger_dir()
    if not d.exists():
        return []
    files = sorted(
        (p for p in d.glob('session_*.jsonl') if exclude is None or p.resolve() != exclude.resolve()),
        key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
        reverse=True,
    )
    removed: list[Path] = []
    for stale in files[max(0, int(keep)):]:
        try:
            stale.unlink(missing_ok=True)
            removed.append(stale)
        except OSError:
            pass
    return removed


class SessionLedger:
    """Append-only JSONL provenance ledger for one TIKI session."""

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        session_id: str | None = None,
        retention_sessions: int = DEFAULT_RETENTION_SESSIONS,
    ):
        self.session_id: str = session_id or uuid.uuid4().hex
        self._retention_sessions = max(1, int(retention_sessions))
        if path is not None:
            self.path = Path(path)
        else:
            stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
            self.path = ledger_dir() / f'session_{stamp}_{self.session_id[:12]}.jsonl'
        self._seq: int = 0
        self._events: list[dict[str, Any]] = []
        self._initialized_file = False

    def _ensure_file(self) -> None:
        if self._initialized_file:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if os.name == 'posix':
            try:
                os.chmod(self.path.parent, 0o700)
            except OSError:
                pass
            fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            os.close(fd)
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        else:
            self.path.touch(exist_ok=True)
        self._initialized_file = True
        prune_old_sessions(
            self.path.parent,
            keep=self._retention_sessions,
            exclude=self.path,
        )

    @property
    def events(self) -> list[dict[str, Any]]:
        """Return a shallow copy of all recorded events in this session."""
        return list(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def record(
        self,
        *,
        actor: str,
        source: str,
        action: str,
        ok: bool = True,
        mutated: bool = False,
        layers: list[dict[str, Any]] | None = None,
        params: dict[str, Any] | None = None,
        diff: dict[str, Any] | None = None,
        error: str | None = None,
        duration_ms: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one event to memory and flush one JSONL line to disk."""
        self._seq += 1
        event: dict[str, Any] = {
            'schema_version': LEDGER_SCHEMA_VERSION,
            'session_id': self.session_id,
            'seq': self._seq,
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'actor': str(actor),
            'source': str(source),
            'action': str(action),
            'ok': bool(ok),
            'mutated': bool(mutated) if ok else False,
        }
        if layers:
            event['layers'] = _sanitize_value(layers)
        if params:
            event['params'] = _sanitize_value(params)
        if ok and diff:
            event['diff'] = _sanitize_value(diff)
        if error:
            event['error'] = _sanitize_value(str(error))
        if duration_ms is not None:
            event['duration_ms'] = round(float(duration_ms), 2)
        if extra:
            sanitized_extra = _sanitize_value(extra)
            if isinstance(sanitized_extra, dict):
                event.update(sanitized_extra)

        self._events.append(copy.deepcopy(event))
        try:
            self._ensure_file()
            line = json.dumps(event, separators=(',', ':'), sort_keys=True) + '\n'
            with self.path.open('a', encoding='utf-8') as fh:
                fh.write(line)
                fh.flush()
        except OSError:
            pass
        return event
