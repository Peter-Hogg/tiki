"""Structured, machine-readable error recovery for TIKI agent interactions.

Provides typed error codes, structured diagnostic payloads (current state,
expected vs. actual input, corrective actions, and preserved underlying
exception info) so AI agents can recover deterministically without guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Machine-readable error codes
AXIS_MISMATCH = 'AXIS_MISMATCH'
CALIBRATION_MISSING = 'CALIBRATION_MISSING'
CHANNEL_AMBIGUOUS = 'CHANNEL_AMBIGUOUS'
MEMORY_BUDGET_EXCEEDED = 'MEMORY_BUDGET_EXCEEDED'
INVALID_LABELS = 'INVALID_LABELS'
STALE_REVISION = 'STALE_REVISION'
INCOMPATIBLE_DIMENSIONS = 'INCOMPATIBLE_DIMENSIONS'
NONFINITE_VALUES = 'NONFINITE_VALUES'
LOSSY_CONVERSION = 'LOSSY_CONVERSION'
MANUAL_REVIEW_REQUIRED = 'MANUAL_REVIEW_REQUIRED'
RESOURCE_BUDGET_EXCEEDED = 'RESOURCE_BUDGET_EXCEEDED'
CONTRACT_VIOLATION = 'CONTRACT_VIOLATION'
REQUEST_CANCELLED = 'REQUEST_CANCELLED'
REQUEST_DEFERRED = 'REQUEST_DEFERRED'
REQUEST_NOT_FOUND = 'REQUEST_NOT_FOUND'
PERMISSION_DENIED = 'PERMISSION_DENIED'
BRIDGE_PAUSED = 'BRIDGE_PAUSED'
LAYER_NOT_FOUND = 'LAYER_NOT_FOUND'
WINDOW_NOT_FOUND = 'WINDOW_NOT_FOUND'
INVALID_PARAMETER = 'INVALID_PARAMETER'
INTERNAL_ERROR = 'INTERNAL_ERROR'

ALL_ERROR_CODES: frozenset[str] = frozenset({
    AXIS_MISMATCH,
    CALIBRATION_MISSING,
    CHANNEL_AMBIGUOUS,
    MEMORY_BUDGET_EXCEEDED,
    INVALID_LABELS,
    STALE_REVISION,
    INCOMPATIBLE_DIMENSIONS,
    NONFINITE_VALUES,
    LOSSY_CONVERSION,
    MANUAL_REVIEW_REQUIRED,
    RESOURCE_BUDGET_EXCEEDED,
    CONTRACT_VIOLATION,
    REQUEST_CANCELLED,
    REQUEST_DEFERRED,
    REQUEST_NOT_FOUND,
    PERMISSION_DENIED,
    BRIDGE_PAUSED,
    LAYER_NOT_FOUND,
    WINDOW_NOT_FOUND,
    INVALID_PARAMETER,
    INTERNAL_ERROR,
})


@dataclass
class StructuredError:
    """Machine-readable diagnostic payload returned alongside human-readable errors."""

    code: str
    message: str
    current_state: dict[str, Any] | None = None
    expected: Any = None
    actual: Any = None
    corrective_actions: list[str] = field(default_factory=list)
    underlying_type: str | None = None
    underlying_message: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            'code': self.code,
            'message': self.message,
        }
        if self.current_state is not None:
            out['current_state'] = self.current_state
        if self.expected is not None:
            out['expected'] = self.expected
        if self.actual is not None:
            out['actual'] = self.actual
        if self.corrective_actions:
            out['corrective_actions'] = list(self.corrective_actions)
        if self.underlying_type:
            out['underlying'] = {
                'type': self.underlying_type,
                'message': self.underlying_message or self.message,
            }
        if self.details:
            out['details'] = dict(self.details)
        return out


class TikiAgentError(RuntimeError):
    """Exception carrying a :class:`StructuredError` payload for agent recovery."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        current_state: dict[str, Any] | None = None,
        expected: Any = None,
        actual: Any = None,
        corrective_actions: list[str] | None = None,
        cause: BaseException | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code if code in ALL_ERROR_CODES else INTERNAL_ERROR
        self.structured = StructuredError(
            code=self.code,
            message=message,
            current_state=current_state,
            expected=expected,
            actual=actual,
            corrective_actions=list(corrective_actions or []),
            underlying_type=type(cause).__name__ if cause is not None else type(self).__name__,
            underlying_message=str(cause) if cause is not None else message,
            details=dict(details or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return self.structured.to_dict()


class TikiAgentValueError(TikiAgentError, ValueError):
    """Structured agent error that also satisfies ``isinstance(exc, ValueError)``."""


def classify_exception(
    exc: BaseException,
    *,
    current_state: dict[str, Any] | None = None,
    method: str | None = None,
) -> StructuredError:
    """Convert any Python/TIKI exception into a structured, actionable error payload."""
    if isinstance(exc, TikiAgentError):
        payload = exc.structured
        if current_state is not None and payload.current_state is None:
            payload = StructuredError(
                code=payload.code,
                message=payload.message,
                current_state=current_state,
                expected=payload.expected,
                actual=payload.actual,
                corrective_actions=list(payload.corrective_actions),
                underlying_type=payload.underlying_type,
                underlying_message=payload.underlying_message,
                details=dict(payload.details),
            )
        return payload

    msg = str(exc)
    low = msg.lower()
    exc_type = type(exc).__name__

    if isinstance(exc, MemoryError) or 'budget' in low and ('memory' in low or 'ram' in low or 'checkpoint' in low):
        return StructuredError(
            code=MEMORY_BUDGET_EXCEEDED,
            message=msg,
            current_state=current_state,
            corrective_actions=[
                'Operate on a spatial crop or single Z/T plane instead of materializing the full array.',
                'Use tiki_snapshot(mode="sample") for lazy datasets.',
                'Save partial layer checkpoints (layers=[...]) or adjust Edit > Options > Memory / Limits.',
            ],
            underlying_type=exc_type,
            underlying_message=msg,
        )

    if isinstance(exc, PermissionError):
        if 'paused' in low:
            return StructuredError(
                code=BRIDGE_PAUSED,
                message=msg,
                current_state=current_state,
                corrective_actions=[
                    'Wait for the scientist to resume the Agent Bridge in Plugins > Agent Activity Log.',
                    'Continue read-only inspection only if permitted.',
                ],
                underlying_type=exc_type,
                underlying_message=msg,
            )
        return StructuredError(
            code=PERMISSION_DENIED,
            message=msg,
            current_state=current_state,
            corrective_actions=[
                'Use read-only tools (tiki_state, tiki_view, tiki_snapshot, tiki_compare) or prefer tiki_action over tiki_exec.',
                'Ask the scientist to enable the required tier under Plugins > Agent Permissions.',
            ],
            underlying_type=exc_type,
            underlying_message=msg,
        )

    if 'split the channels' in low or ('channel' in low and ('ambiguous' in low or 'split' in low or 'multichannel' in low)):
        return StructuredError(
            code=CHANNEL_AMBIGUOUS,
            message=msg,
            current_state=current_state,
            expected='Single-channel image layer (no C axis)',
            actual='Multi-channel image layer',
            corrective_actions=[
                'Inspect channel names/indices via tiki_state().',
                'Run Image > Color > Split Channels (or select a specific split channel layer) before thresholding or filtering.',
            ],
            underlying_type=exc_type,
            underlying_message=msg,
        )

    if 'no axis' in low or 'axis' in low and ('mismatch' in low or 'unknown' in low or 'no z or t' in low or 'axes' in low):
        return StructuredError(
            code=AXIS_MISMATCH,
            message=msg,
            current_state=current_state,
            corrective_actions=[
                'Inspect layer axes via tiki_state().',
                'Verify axis roles in Image > Properties or ask the scientist to confirm ambiguous dimensions.',
            ],
            underlying_type=exc_type,
            underlying_message=msg,
        )

    if 'calibration' in low or ('scale' in low and 'missing' in low):
        return StructuredError(
            code=CALIBRATION_MISSING,
            message=msg,
            current_state=current_state,
            corrective_actions=[
                'Inspect physical steps/units in tiki_state().',
                'Ask the scientist for pixel size / z-step and set calibration via tiki_action(method="set_scale", ...).',
            ],
            underlying_type=exc_type,
            underlying_message=msg,
        )

    if 'shape' in low and ('differ' in low or 'mismatch' in low or 'match' in low or 'incompatible' in low):
        return StructuredError(
            code=INCOMPATIBLE_DIMENSIONS,
            message=msg,
            current_state=current_state,
            corrective_actions=[
                'Check layer shapes and ndim via tiki_state().',
                'Ensure both layers operate on matching spatial planes or volumes before comparing or overlaying.',
            ],
            underlying_type=exc_type,
            underlying_message=msg,
        )

    if 'nan' in low or 'inf' in low or 'non-finite' in low or 'nonfinite' in low:
        return StructuredError(
            code=NONFINITE_VALUES,
            message=msg,
            current_state=current_state,
            corrective_actions=[
                'Inspect image statistics and check for NaN/Inf pixels.',
                'Use Process > Noise > Remove NaNs or mask invalid pixels before quantitative analysis.',
            ],
            underlying_type=exc_type,
            underlying_message=msg,
        )

    if 'no window' in low or 'window index' in low or 'no image window' in low:
        return StructuredError(
            code=WINDOW_NOT_FOUND,
            message=msg,
            current_state=current_state,
            corrective_actions=[
                'Call tiki_state() to list currently open windows.',
                'Omit the window argument to target the active window, or open an image first.',
            ],
            underlying_type=exc_type,
            underlying_message=msg,
        )

    if 'no ' in low and 'layer' in low or 'layer(s) not found' in low:
        return StructuredError(
            code=LAYER_NOT_FOUND,
            message=msg,
            current_state=current_state,
            corrective_actions=[
                'Call tiki_state() to inspect available layer names and types.',
                'Verify whether the target layer is an Image or Labels layer.',
            ],
            underlying_type=exc_type,
            underlying_message=msg,
        )

    if 'label' in low and ('invalid' in low or 'negative' in low or 'float' in low or 'no labels' in low):
        return StructuredError(
            code=INVALID_LABELS,
            message=msg,
            current_state=current_state,
            corrective_actions=[
                'Ensure labels are non-negative integer arrays (0 = background, 1..N = object IDs).',
                'Create a Labels layer via tiki_action(method="threshold", ...) or tiki.add_labels(...).',
            ],
            underlying_type=exc_type,
            underlying_message=msg,
        )

    if isinstance(exc, (ValueError, TypeError, KeyError, IndexError)):
        actions = ['Check parameter names, types, and valid enum values in the tool schema.']
        if method:
            actions.append(f'Inspect current session state with tiki_state() before retrying {method!r}.')
        return StructuredError(
            code=INVALID_PARAMETER,
            message=msg,
            current_state=current_state,
            corrective_actions=actions,
            underlying_type=exc_type,
            underlying_message=msg,
        )

    return StructuredError(
        code=INTERNAL_ERROR,
        message=msg,
        current_state=current_state,
        corrective_actions=[
            'Inspect current state via tiki_state() and check the underlying exception message.',
            'Restore a saved checkpoint via tiki_checkpoint(action="restore", ...) if partial changes occurred.',
        ],
        underlying_type=exc_type,
        underlying_message=msg,
    )
