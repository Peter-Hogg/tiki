"""Agent scientific autonomy modes and resource budget controls.

Strictly separates **execution permissions** (``readonly``, ``api``, ``exec`` —
what technical APIs an agent may invoke) from **scientific autonomy**
(``assistant``, ``collaborative``, ``autonomous``, ``research`` — how much
scientific decision-making requires scientist consultation).
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from typing import Any

from . import errors as err_mod

AUTONOMY_MODES: tuple[str, ...] = (
    'assistant',
    'collaborative',
    'autonomous',
    'research',
)

AUTONOMY_DESCRIPTIONS: dict[str, str] = {
    'assistant': 'Review consequential analysis actions and assumptions with the scientist before execution.',
    'collaborative': 'Perform routine operations independently and request scientific input on consequential assumptions or visual verification.',
    'autonomous': 'Operate independently within explicitly configured scientific contracts and resource budgets.',
    'research': 'Explore parameter alternatives, compare candidates quantitatively, and evaluate robustness.',
}


@dataclass
class ResourceBudgets:
    """Configurable local-only resource budgets for agent operations."""

    max_runtime_s: float = 120.0
    max_ram_mb: int = 1024
    max_gpu_mb: int = 0  # 0 = unmeasured / unlimited
    max_candidates: int = 24
    max_snapshot_size: int = 1024
    max_output_mb: int = 512

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> ResourceBudgets:
        if not isinstance(raw, dict):
            return cls()
        defaults = cls()

        def _f(key: str, lo: float, hi: float, default: float) -> float:
            try:
                return max(lo, min(hi, float(raw.get(key, default))))
            except (TypeError, ValueError):
                return default

        def _i(key: str, lo: int, hi: int, default: int) -> int:
            try:
                return max(lo, min(hi, int(raw.get(key, default))))
            except (TypeError, ValueError):
                return default

        return cls(
            max_runtime_s=_f('max_runtime_s', 5.0, 3600.0, defaults.max_runtime_s),
            max_ram_mb=_i('max_ram_mb', 64, 131072, defaults.max_ram_mb),
            max_gpu_mb=_i('max_gpu_mb', 0, 131072, defaults.max_gpu_mb),
            max_candidates=_i('max_candidates', 1, 200, defaults.max_candidates),
            max_snapshot_size=_i('max_snapshot_size', 128, 4096, defaults.max_snapshot_size),
            max_output_mb=_i('max_output_mb', 16, 65536, defaults.max_output_mb),
        )


def current_gpu_memory_mb() -> float | None:
    """Measure allocated GPU memory in MiB if torch/cupy is already loaded, else None."""
    torch_mod = sys.modules.get('torch')
    if torch_mod is not None:
        try:
            cuda = getattr(torch_mod, 'cuda', None)
            if cuda is not None and cuda.is_available():
                return float(cuda.memory_allocated()) / (2**20)
        except Exception:
            pass
    cupy_mod = sys.modules.get('cupy')
    if cupy_mod is not None:
        try:
            pool = cupy_mod.get_default_memory_pool()
            return float(pool.used_bytes()) / (2**20)
        except Exception:
            pass
    return None


@dataclass
class AutonomyConfig:
    """Combined scientific autonomy mode and resource budgets (separate from execution permissions)."""

    mode: str = 'collaborative'
    budgets: ResourceBudgets = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.mode not in AUTONOMY_MODES:
            self.mode = 'collaborative'
        if self.budgets is None:
            self.budgets = ResourceBudgets()

    def to_dict(self) -> dict[str, Any]:
        return {
            'autonomy_mode': self.mode,
            'description': AUTONOMY_DESCRIPTIONS[self.mode],
            'budgets': self.budgets.to_dict(),
            'gpu_memory_mb': current_gpu_memory_mb(),
        }

    def check_snapshot_size(self, requested: int) -> int:
        cap = int(self.budgets.max_snapshot_size)
        if int(requested) > cap:
            raise err_mod.TikiAgentError(
                err_mod.RESOURCE_BUDGET_EXCEEDED,
                f'Requested snapshot max_size={requested} exceeds configured budget max_snapshot_size={cap}.',
                expected=f'<= {cap}',
                actual=int(requested),
                corrective_actions=[
                    f'Retry with max_size={cap} or use bbox/tile_id for a full-resolution zoomed crop.',
                    'Adjust snapshot budget in Edit > Options > Memory / Limits.',
                ],
            )
        return int(requested)

    def check_candidates(self, requested: int) -> int:
        cap = int(self.budgets.max_candidates)
        if int(requested) > cap:
            raise err_mod.TikiAgentError(
                err_mod.RESOURCE_BUDGET_EXCEEDED,
                f'Requested {requested} candidates exceeds configured budget max_candidates={cap}.',
                expected=f'<= {cap}',
                actual=int(requested),
                corrective_actions=[
                    f'Reduce max_candidates to <= {cap} or use random search with a narrower parameter range.',
                ],
            )
        return int(requested)

    def check_runtime(self, requested_s: float) -> float:
        cap = float(self.budgets.max_runtime_s)
        if float(requested_s) > cap:
            raise err_mod.TikiAgentError(
                err_mod.RESOURCE_BUDGET_EXCEEDED,
                f'Requested timeout/runtime {requested_s:.1f}s exceeds configured budget max_runtime_s={cap:.1f}s.',
                expected=f'<= {cap:.1f}s',
                actual=float(requested_s),
                corrective_actions=[f'Retry with runtime/timeout <= {cap:.1f}s or prototype on a smaller ROI.'],
            )
        return float(requested_s)

    def check_output_bytes(self, n_bytes: int) -> None:
        cap_bytes = int(self.budgets.max_output_mb) * (2**20)
        if int(n_bytes) > cap_bytes:
            raise err_mod.TikiAgentError(
                err_mod.MEMORY_BUDGET_EXCEEDED,
                f'Output size ({n_bytes / (2**20):.1f} MB) exceeds configured budget max_output_mb={self.budgets.max_output_mb} MB.',
                expected=f'<= {self.budgets.max_output_mb} MB',
                actual=f'{n_bytes / (2**20):.1f} MB',
                corrective_actions=['Reduce output scope/region or raise max_output_mb in Memory & Limits.'],
            )

    def check_gpu_budget(self) -> None:
        if self.budgets.max_gpu_mb <= 0:
            return
        used = current_gpu_memory_mb()
        if used is not None and used > float(self.budgets.max_gpu_mb):
            raise err_mod.TikiAgentError(
                err_mod.RESOURCE_BUDGET_EXCEEDED,
                f'GPU memory usage ({used:.1f} MB) exceeds configured max_gpu_mb={self.budgets.max_gpu_mb} MB.',
                expected=f'<= {self.budgets.max_gpu_mb} MB',
                actual=f'{used:.1f} MB',
                corrective_actions=['Release GPU tensors or fall back to CPU tiled processing.'],
            )

    def requires_pre_approval(self, action_kind: str) -> bool:
        """Return True if the active scientific autonomy mode asks for scientist review first."""
        if self.mode == 'assistant':
            return action_kind in ('consequential_action', 'batch_run', 'exec_code', 'destructive')
        if self.mode == 'collaborative':
            return action_kind in ('batch_run', 'destructive')
        if self.mode in ('autonomous', 'research'):
            return action_kind == 'destructive'
        return False
