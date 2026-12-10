"""Persistent user settings (Edit ▸ Options ▸ Memory & Limits…)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class MemorySettings:
    """User-configurable memory and retention budgets for Undo and Agent Checkpoints."""

    undo_max_mb: int = 256
    undo_max_steps: int = 10
    checkpoint_max_mb: int = 512
    checkpoint_max_count: int = 10
    checkpoint_disk_spill_mb: int = 64

    @property
    def undo_max_bytes(self) -> int:
        return int(self.undo_max_mb) * (2**20)

    @property
    def checkpoint_max_bytes(self) -> int:
        return int(self.checkpoint_max_mb) * (2**20)

    @property
    def checkpoint_disk_spill_bytes(self) -> int:
        return int(self.checkpoint_disk_spill_mb) * (2**20)


_BOUNDS: dict[str, tuple[int, int]] = {
    'undo_max_mb': (16, 65536),
    'undo_max_steps': (1, 100),
    'checkpoint_max_mb': (32, 65536),
    'checkpoint_max_count': (1, 50),
    'checkpoint_disk_spill_mb': (0, 4096),
}


def settings_path() -> Path:
    cfg = Path(os.environ.get('TIKI_CONFIG_DIR') or (Path.home() / '.config' / 'tiki'))
    return cfg / 'settings.json'


def _clamp(name: str, value: object, default: int) -> int:
    lo, hi = _BOUNDS[name]
    try:
        v = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def load() -> MemorySettings:
    """Load persisted settings, falling back to defaults on missing or invalid data."""
    defaults = MemorySettings()
    path = settings_path()
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(raw, dict):
            return defaults
    except (OSError, ValueError, TypeError):
        return defaults
    return MemorySettings(
        undo_max_mb=_clamp('undo_max_mb', raw.get('undo_max_mb'), defaults.undo_max_mb),
        undo_max_steps=_clamp('undo_max_steps', raw.get('undo_max_steps'), defaults.undo_max_steps),
        checkpoint_max_mb=_clamp('checkpoint_max_mb', raw.get('checkpoint_max_mb'), defaults.checkpoint_max_mb),
        checkpoint_max_count=_clamp('checkpoint_max_count', raw.get('checkpoint_max_count'), defaults.checkpoint_max_count),
        checkpoint_disk_spill_mb=_clamp(
            'checkpoint_disk_spill_mb',
            raw.get('checkpoint_disk_spill_mb'),
            defaults.checkpoint_disk_spill_mb,
        ),
    )


def save(cfg: MemorySettings) -> Path:
    """Persist ``cfg`` to ``settings_path()`` (clamped to valid bounds)."""
    defaults = MemorySettings()
    cleaned = MemorySettings(
        undo_max_mb=_clamp('undo_max_mb', cfg.undo_max_mb, defaults.undo_max_mb),
        undo_max_steps=_clamp('undo_max_steps', cfg.undo_max_steps, defaults.undo_max_steps),
        checkpoint_max_mb=_clamp('checkpoint_max_mb', cfg.checkpoint_max_mb, defaults.checkpoint_max_mb),
        checkpoint_max_count=_clamp('checkpoint_max_count', cfg.checkpoint_max_count, defaults.checkpoint_max_count),
        checkpoint_disk_spill_mb=_clamp(
            'checkpoint_disk_spill_mb',
            cfg.checkpoint_disk_spill_mb,
            defaults.checkpoint_disk_spill_mb,
        ),
    )
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cleaned), indent=2) + '\n', encoding='utf-8')
    return path
