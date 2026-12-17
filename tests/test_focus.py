"""Tests for centralized non-focus-stealing window policy (src/tiki/focus.py)."""

from __future__ import annotations

import uuid

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QWidget

from tiki import focus
from tiki.app import Tiki


@pytest.fixture
def tiki_app(qtbot):
    app = Tiki()
    qtbot.addWidget(app)
    yield app
    app.stop_agent_bridge()
    app.windows.close_all()
    app.results.close()


def test_suppressed_context_is_reentrant_and_restores_on_error():
    prev = focus.get_global_no_focus()
    focus.set_global_no_focus(False)
    try:
        assert not focus.is_suppressed()
        with focus.suppressed():
            assert focus.is_suppressed()
            with focus.suppressed():
                assert focus.is_suppressed()
            assert focus.is_suppressed()
        assert not focus.is_suppressed()

        with pytest.raises(RuntimeError):
            with focus.suppressed():
                assert focus.is_suppressed()
                raise RuntimeError('boom')
        assert not focus.is_suppressed()
    finally:
        focus.set_global_no_focus(prev)


def test_global_toggle_and_window_menu_action(tiki_app):
    prev = focus.get_global_no_focus()
    try:
        tiki_app.set_no_focus(False)
        assert not focus.get_global_no_focus()
        assert not tiki_app._no_focus_action.isChecked()

        tiki_app.set_no_focus(True)
        assert focus.get_global_no_focus()
        assert tiki_app._no_focus_action.isChecked()

        # Toggling with None flips the state
        assert tiki_app.set_no_focus() is False
        assert not focus.get_global_no_focus()
        assert not tiki_app._no_focus_action.isChecked()

        # Window menu includes the action and stays synced
        focus.set_global_no_focus(True)
        tiki_app._fill_window_menu()
        assert tiki_app._no_focus_action in tiki_app.window_menu.actions()
        assert tiki_app._no_focus_action.isChecked()
    finally:
        focus.set_global_no_focus(prev)


def test_new_window_and_activate_respect_focus_policy(tiki_app, monkeypatch):
    prev = focus.get_global_no_focus()
    try:
        focus.set_global_no_focus(True)
        v1 = tiki_app.open_data(np.zeros((16, 16), dtype=np.float32), 'bg1.tif')
        v2 = tiki_app.open_data(np.zeros((16, 16), dtype=np.float32), 'bg2.tif')
        assert v1.window._qt_window.testAttribute(Qt.WA_ShowWithoutActivating)
        assert v2.window._qt_window.testAttribute(Qt.WA_ShowWithoutActivating)

        # activate() updates TIKI's internal active viewer without raising/activating OS window
        calls = []
        qwin1 = v1.window._qt_window
        monkeypatch.setattr(qwin1, 'raise_', lambda: calls.append('raise'))
        monkeypatch.setattr(qwin1, 'activateWindow', lambda: calls.append('activate'))
        tiki_app.windows.activate(v1)
        assert tiki_app.windows.active is v1
        assert calls == []

        # When focus suppression is off, activate() raises and activates normally
        focus.set_global_no_focus(False)
        tiki_app.windows.activate(v1)
        assert calls == ['raise', 'activate']
        assert not qwin1.testAttribute(Qt.WA_ShowWithoutActivating)
    finally:
        focus.set_global_no_focus(prev)


def test_agent_bridge_suppresses_focus_even_when_global_toggle_off(tiki_app):
    prev = focus.get_global_no_focus()
    focus.set_global_no_focus(False)
    try:
        assert not focus.is_suppressed()
        b = tiki_app.start_agent_bridge(name=f'tiki-focus-{uuid.uuid4().hex[:8]}')
        b.permission_mode = 'exec'

        # Inside an agent RPC, focus stealing is suppressed and new windows get WA_ShowWithoutActivating
        res = b.handle(
            'exec',
            {
                'code': (
                    'import numpy as np\n'
                    'from tiki import focus\n'
                    'print("SUPPRESSED:", focus.is_suppressed())\n'
                    'tiki.show(np.zeros((16, 16), dtype=np.float32), "agent_img.tif")\n'
                )
            },
        )
        assert 'SUPPRESSED: True' in (res.get('output') or '')
        assert not focus.is_suppressed()

        v = tiki_app.windows.active
        assert v is not None and v.title == 'agent_img.tif'
        assert v.window._qt_window.testAttribute(Qt.WA_ShowWithoutActivating)

        # Even if an agent call raises, suppression is cleanly restored
        with pytest.raises(ValueError):
            b.handle('nonexistent_method')
        assert not focus.is_suppressed()
    finally:
        focus.set_global_no_focus(prev)


def test_app_event_filter_marks_top_level_widgets(tiki_app, qtbot):
    prev = focus.get_global_no_focus()
    try:
        focus.set_global_no_focus(True)
        w = QWidget()
        qtbot.addWidget(w)
        w.show()
        assert w.testAttribute(Qt.WA_ShowWithoutActivating)
        w.close()
    finally:
        focus.set_global_no_focus(prev)
