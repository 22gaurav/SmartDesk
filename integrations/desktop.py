"""Pick the desktop integration for the running platform.

* macOS   – ``macos_finder.FinderBridge`` (Finder via AppleScript, AppKit screens)
* Windows – ``windows_desktop.WindowsDesktopBridge`` (Explorer via IFolderView)
* other   – none; the app runs in demo mode with ``MockFinder``.

All bridges share one interface: read_positions, set_positions, get_arrangement,
set_arrangement, stacks_enabled, desktop_icons_hidden, screen_info,
check_desktop_access, plus ``shell_name`` and ``permission_help`` for messages.
"""
from __future__ import annotations

import sys
from pathlib import Path

from integrations.macos_finder import FinderBridge, MockFinder  # noqa: F401


def native_supported() -> bool:
    return sys.platform in ("darwin", "win32")


def native_bridge():
    if sys.platform == "win32":
        from integrations.windows_desktop import WindowsDesktopBridge

        return WindowsDesktopBridge()
    if sys.platform == "darwin":
        return FinderBridge()
    raise RuntimeError("No desktop integration for this platform")


def desktop_dir() -> Path:
    if sys.platform == "win32":
        from integrations.windows_desktop import user_desktop_dir

        return user_desktop_dir()
    return Path.home() / "Desktop"


def shell_name() -> str:
    return "File Explorer" if sys.platform == "win32" else "Finder"
