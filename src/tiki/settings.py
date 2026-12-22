"""Persistent user settings (Edit ▸ Options ▸ Memory & Limits…)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class MemorySettings:
    """User-configurable memory, retention, autonomy, and resource budgets."""

    undo_max_mb: int = 256
    undo_max_steps: int = 10
    checkpoint_max_mb: int = 512
    checkpoint_max_count: int = 10
    checkpoint_disk_spill_mb: int = 64
    autonomy_mode: str = 'collaborative'
    agent_max_runtime_s: int = 120
    agent_max_ram_mb: int = 1024
    agent_max_gpu_mb: int = 0
    agent_max_candidates: int = 24
    agent_max_snapshot_size: int = 1024
    agent_max_output_mb: int = 512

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
    'agent_max_runtime_s': (5, 3600),
    'agent_max_ram_mb': (64, 131072),
    'agent_max_gpu_mb': (0, 131072),
    'agent_max_candidates': (1, 200),
    'agent_max_snapshot_size': (128, 4096),
    'agent_max_output_mb': (16, 65536),
}
_VALID_AUTONOMY_MODES = ('assistant', 'collaborative', 'autonomous', 'research')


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


def _clean_mode(val: object, default: str) -> str:
    s = str(val).strip().lower() if val is not None else ''
    return s if s in _VALID_AUTONOMY_MODES else default


def _build_cleaned(raw: dict) -> MemorySettings:
    defaults = MemorySettings()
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
        autonomy_mode=_clean_mode(raw.get('autonomy_mode'), defaults.autonomy_mode),
        agent_max_runtime_s=_clamp('agent_max_runtime_s', raw.get('agent_max_runtime_s'), defaults.agent_max_runtime_s),
        agent_max_ram_mb=_clamp('agent_max_ram_mb', raw.get('agent_max_ram_mb'), defaults.agent_max_ram_mb),
        agent_max_gpu_mb=_clamp('agent_max_gpu_mb', raw.get('agent_max_gpu_mb'), defaults.agent_max_gpu_mb),
        agent_max_candidates=_clamp('agent_max_candidates', raw.get('agent_max_candidates'), defaults.agent_max_candidates),
        agent_max_snapshot_size=_clamp(
            'agent_max_snapshot_size', raw.get('agent_max_snapshot_size'), defaults.agent_max_snapshot_size
        ),
        agent_max_output_mb=_clamp('agent_max_output_mb', raw.get('agent_max_output_mb'), defaults.agent_max_output_mb),
    )


def to_autonomy_config(cfg: MemorySettings):
    """Build an :class:`tiki.autonomy.AutonomyConfig` from persisted settings."""
    from .autonomy import AutonomyConfig, ResourceBudgets

    return AutonomyConfig(
        mode=cfg.autonomy_mode,
        budgets=ResourceBudgets(
            max_runtime_s=float(cfg.agent_max_runtime_s),
            max_ram_mb=int(cfg.agent_max_ram_mb),
            max_gpu_mb=int(cfg.agent_max_gpu_mb),
            max_candidates=int(cfg.agent_max_candidates),
            max_snapshot_size=int(cfg.agent_max_snapshot_size),
            max_output_mb=int(cfg.agent_max_output_mb),
        ),
    )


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
    return _build_cleaned(raw)


def save(cfg: MemorySettings) -> Path:
    """Persist ``cfg`` to ``settings_path()`` (clamped to valid bounds)."""
    cleaned = _build_cleaned(asdict(cfg))
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cleaned), indent=2) + '\n', encoding='utf-8')
    return path
