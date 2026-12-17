"""Launch TIKI: ``tiki [image ...]`` or ``python -m tiki [image ...]``."""

from __future__ import annotations

import argparse
import sys


def _version() -> str:
    try:
        from importlib.metadata import version

        return version('napari-tiki')
    except Exception:
        from . import __version__

        return __version__


def main(argv: list[str] | None = None) -> int:
    import os

    if sys.stdout is None:
        sys.stdout = open(os.devnull, 'w', encoding='utf-8')  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = open(os.devnull, 'w', encoding='utf-8')  # noqa: SIM115

    parser = argparse.ArgumentParser(
        prog='tiki',
        description='TIKI Is Kinda ImageJ: an ImageJ-style toolbar for napari image windows.',
        epilog='Files can also be dragged onto the toolbar or any image window.',
    )
    parser.add_argument('files', nargs='*', help='images (.tif, .npy, ...), folders, ImageJ ROIs (.roi, .zip) '
                                                 'or macros (.py) to open')
    parser.add_argument('--sample', action='store_true', help='open a small synthetic movie to try TIKI')
    parser.add_argument('--new-instance', action='store_true',
                        help='start a separate TIKI toolbar instead of opening in a running one')
    parser.add_argument('--version', action='version', version=f'TIKI {_version()}')
    parser.add_argument('--install-desktop', action='store_true',
                        help='add TIKI to the application menu (Linux): pin it to the dock, drop files on it')
    parser.add_argument('--uninstall-desktop', action='store_true', help='remove the application-menu launcher')
    parser.add_argument('--no-splash', action='store_true', help='skip the startup splash screen')
    parser.add_argument('--agent-bridge', action='store_true',
                        help='enable the local Agent Bridge for MCP / external AI agents')
    parser.add_argument('--headless', action='store_true',
                        help='run offscreen without showing GUI windows (useful with --agent-bridge)')
    parser.add_argument('--no-focus', action='store_true',
                        help='open and update windows without stealing OS keyboard focus')
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.headless:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        args.no_splash = True
    if args.no_focus:
        os.environ['TIKI_NO_FOCUS'] = '1'

    if args.install_desktop or args.uninstall_desktop:
        from . import desktop

        try:
            paths = desktop.install() if args.install_desktop else desktop.uninstall()
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            return 1
        verb = 'Installed' if args.install_desktop else 'Removed'
        for p in paths:
            print(f'{verb} {p}')
        if args.install_desktop:
            print('TIKI is now in your applications menu (it may take a moment to appear).')
        return 0

    import os

    from . import instance

    if not args.new_instance and instance.send_to_running(args.files, sample=args.sample):
        return 0

    # Show a lightweight splash screen before importing napari/scipy so
    # double-clicking the app icon gives immediate visual feedback.
    splash = None
    splash_mod = None
    if not args.no_splash and os.environ.get('QT_QPA_PLATFORM') != 'offscreen':
        try:
            from qtpy.QtWidgets import QApplication

            from . import splash as splash_mod

            qapp = QApplication.instance() or QApplication(sys.argv)
            splash = splash_mod.show_splash(qapp, _version(), 'Loading napari…')
        except Exception:
            splash = None

    from napari.qt import get_qapp
    from qtpy.QtGui import QIcon

    from . import desktop, focus
    from .app import Tiki, install_excepthook

    app = get_qapp()
    if splash_mod is not None:
        splash_mod.update_splash(splash, app, 'Building toolbar…')
    # match the launcher (StartupWMClass / desktop file) so the dock groups
    # TIKI's windows under its icon instead of an anonymous "napari" entry
    app.setApplicationName(desktop.APP_ID)
    app.setDesktopFileName(desktop.APP_ID)
    app.setWindowIcon(QIcon(str(desktop.ICON)))
    tiki = Tiki()
    install_excepthook(tiki)
    if not args.new_instance:
        tiki._instance_server = instance.listen(tiki)
    if args.agent_bridge:
        tiki.start_agent_bridge()
    if not args.headless:
        focus.show_window(tiki)
    if splash_mod is not None:
        splash_mod.finish_splash(splash, app, tiki)
    if args.files:
        tiki.open_dropped(args.files)
    if args.sample:
        tiki.open_sample_movie()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
