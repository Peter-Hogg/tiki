"""Centralized window-focus policy for TIKI.

Controls whether newly opened or raised windows are allowed to steal OS
keyboard focus.  Focus stealing is suppressed when:

- The global "Don't Steal Focus" toggle is enabled (UI menu, ``--no-focus``,
  or ``TIKI_NO_FOCUS=1``), or
- Code is running inside a ``with focus.suppressed():`` block (such as an
  Agent Bridge RPC call).

Keeping all focus decisions here provides a single hook for future policies
(e.g., smart background detection).
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator

from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtWidgets import QApplication, QWidget

_TRUTHY = frozenset({'1', 'true', 'yes', 'on'})


def _env_no_focus() -> bool:
    return os.environ.get('TIKI_NO_FOCUS', '').strip().lower() in _TRUTHY


_global_no_focus: bool = _env_no_focus()
_suppress_depth: int = 0
_event_filter: _NoFocusEventFilter | None = None


def get_global_no_focus() -> bool:
    """Return True if global non-focus-stealing mode is enabled."""
    return _global_no_focus


def set_global_no_focus(enabled: bool) -> bool:
    """Enable or disable global non-focus-stealing mode."""
    global _global_no_focus
    _global_no_focus = bool(enabled)
    return _global_no_focus


def is_suppressed() -> bool:
    """Return True if windows should currently be shown without stealing focus."""
    return _global_no_focus or _suppress_depth > 0


@contextmanager
def suppressed(enabled: bool = True) -> Iterator[None]:
    """Temporarily suppress focus stealing within this block (re-entrant)."""
    global _suppress_depth
    if not enabled:
        yield
        return
    _suppress_depth += 1
    try:
        yield
    finally:
        _suppress_depth = max(0, _suppress_depth - 1)


def prepare_window(widget) -> bool:
    """Configure ``WA_ShowWithoutActivating`` on ``widget`` for the current policy.

    Returns True if focus stealing is currently suppressed.
    """
    suppress = is_suppressed()
    if widget is not None and hasattr(widget, 'setAttribute'):
        widget.setAttribute(Qt.WA_ShowWithoutActivating, suppress)
    return suppress


def show_window(
    widget,
    *,
    raise_window: bool = False,
    activate: bool = False,
    restore_minimized: bool = True,
) -> None:
    """Show ``widget``, suppressing focus/raise/activation when policy requires."""
    if widget is None:
        return
    suppress = prepare_window(widget)
    is_min = bool(hasattr(widget, 'isMinimized') and widget.isMinimized())
    if is_min:
        if not suppress and restore_minimized and hasattr(widget, 'showNormal'):
            widget.showNormal()
    elif hasattr(widget, 'show'):
        widget.show()
    if not suppress:
        if raise_window and hasattr(widget, 'raise_'):
            widget.raise_()
        if activate and hasattr(widget, 'activateWindow'):
            widget.activateWindow()


def raise_window(widget) -> None:
    """Raise ``widget`` unless focus stealing is currently suppressed."""
    if widget is not None and not is_suppressed() and hasattr(widget, 'raise_'):
        widget.raise_()


def activate_window(widget) -> None:
    """Activate ``widget`` unless focus stealing is currently suppressed."""
    if widget is not None and not is_suppressed() and hasattr(widget, 'activateWindow'):
        widget.activateWindow()


def focus_widget(widget) -> None:
    """Give keyboard focus to ``widget`` unless focus stealing is suppressed."""
    if widget is not None and not is_suppressed() and hasattr(widget, 'setFocus'):
        widget.setFocus()


class _NoFocusEventFilter(QObject):
    """App-wide safeguard setting ``WA_ShowWithoutActivating`` on top-level windows."""

    _WATCHED = (
        QEvent.Polish,
        QEvent.ShowToParent,
        QEvent.WinIdChange,
        QEvent.Show,
    )

    def eventFilter(self, obj, event):
        if (
            event.type() in self._WATCHED
            and isinstance(obj, QWidget)
            and obj.isWindow()
        ):
            obj.setAttribute(Qt.WA_ShowWithoutActivating, is_suppressed())
        return False


def install_event_filter(qapp: QApplication | None = None) -> _NoFocusEventFilter | None:
    """Install the app-wide non-activating window event filter (idempotent)."""
    global _event_filter
    app = qapp or QApplication.instance()
    if app is None:
        return None
    if _event_filter is not None:
        try:
            # Verify the underlying C++ QObject is still alive and attached to this app.
            if _event_filter.parent() is app:
                return _event_filter
        except RuntimeError:
            _event_filter = None
    _event_filter = _NoFocusEventFilter(app)
    app.installEventFilter(_event_filter)
    return _event_filter
