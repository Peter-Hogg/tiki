"""Session-wide pytest configuration for TIKI."""

from __future__ import annotations

import pytest

from tiki import focus


@pytest.fixture(autouse=True, scope='session')
def _suppress_window_focus_during_tests():
    """Keep test windows from stealing OS focus when running pytest on a live desktop."""
    prev = focus.get_global_no_focus()
    focus.set_global_no_focus(True)
    focus.install_event_filter()
    try:
        yield
    finally:
        focus.set_global_no_focus(prev)
