"""macOS Finder and screen integration.

* Desktop icon positions are read and written through Finder's documented
  AppleScript dictionary (``desktop position`` of desktop items). Names are
  passed to ``osascript`` as argv, never interpolated into script text.
* Screen geometry comes from PyObjC/AppKit (``NSScreen``); Dock settings and
  Finder view settings are *read* with ``defaults``. Nothing writes .DS_Store.
* Finder settings are only changed through Finder's scripting dictionary, and
  only when the UI has obtained the user's explicit approval.

``MockFinder`` mimics the same interface for tests and demo mode.
"""
from __future__ import annotations

import plistlib
import subprocess
import sys
from pathlib import Path

from core.layout_engine import ScreenInfo

PERMISSION_HELP = (
    "SmartDesk AI needs permission to control Finder to read and move desktop icons.\n\n"
    "Open System Settings → Privacy & Security → Automation, find SmartDesk AI "
    "(or Terminal/Python when running from source) and enable “Finder”.\n"
    "If no prompt appeared, run in Terminal:  tccutil reset AppleEvents\n"
    "and try again; macOS will ask once more."
)
DESKTOP_ACCESS_HELP = (
    "SmartDesk AI could not read your Desktop folder.\n\n"
    "Open System Settings → Privacy & Security → Files and Folders, find SmartDesk AI "
    "and enable “Desktop Folder”."
)

READ_SCRIPT = r'''
tell application "Finder"
    set out to ""
    set theItems to every item of desktop
    repeat with i in theItems
        try
            set p to desktop position of i
            set out to out & (name of i) & tab & ((item 1 of p) as integer) & tab & ((item 2 of p) as integer) & linefeed
        end try
    end repeat
    return out
end tell
'''

WRITE_SCRIPT = r'''
on run argv
    set out to ""
    tell application "Finder"
        set i to 1
        repeat while i ≤ (count of argv)
            set n to item i of argv
            set x to (item (i + 1) of argv) as integer
            set y to (item (i + 2) of argv) as integer
            try
                set desktop position of item n of desktop to {x, y}
                set out to out & "ok" & tab & n & linefeed
            on error errMsg
                set out to out & "error" & tab & n & tab & errMsg & linefeed
            end try
            set i to i + 3
        end repeat
    end tell
    return out
end run
'''

GET_ARRANGEMENT = 'tell application "Finder" to return (arrangement of icon view options of window of desktop) as text'
SET_ARRANGEMENT = '''
on run argv
    tell application "Finder"
        if item 1 of argv is "not arranged" then
            set arrangement of icon view options of window of desktop to not arranged
        else if item 1 of argv is "snap to grid" then
            set arrangement of icon view options of window of desktop to snap to grid
        end if
    end tell
end run
'''
GET_ICON_SIZE = 'tell application "Finder" to return icon size of icon view options of window of desktop'


class FinderPermissionError(Exception):
    pass


class FinderError(Exception):
    pass


def _osascript(script: str, args: list[str] | None = None, timeout: float = 60) -> str:
    proc = subprocess.run(["osascript", "-e", script, *(args or [])],
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        err = proc.stderr.strip()
        if "-1743" in err or "Not authorized" in err or "not allowed" in err.lower():
            raise FinderPermissionError(PERMISSION_HELP)
        raise FinderError(err or "osascript failed")
    return proc.stdout


def _read_defaults(domain: str) -> dict:
    try:
        out = subprocess.run(["defaults", "export", domain, "-"], capture_output=True,
                             timeout=5).stdout
        return plistlib.loads(out) if out else {}
    except Exception:
        return {}


class FinderBridge:
    """Real Finder integration (macOS only)."""

    is_mock = False
    shell_name = "Finder"
    permission_help = PERMISSION_HELP
    write_access_help = ""

    def __init__(self) -> None:
        self.desktop = Path.home() / "Desktop"

    @staticmethod
    def available() -> bool:
        return sys.platform == "darwin"

    # -- positions ----------------------------------------------------------
    def read_positions(self) -> dict[str, tuple[float, float]]:
        out = _osascript(READ_SCRIPT)
        positions = {}
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                try:
                    positions[parts[0]] = (float(parts[1]), float(parts[2]))
                except ValueError:
                    continue
        return positions

    def set_positions(self, positions: dict[str, tuple[float, float]]) -> dict:
        args: list[str] = []
        for name, (x, y) in positions.items():
            args += [name, str(int(round(x))), str(int(round(y)))]
        report = {"ok": [], "errors": {}}
        # Chunk to keep argv small and give Finder time between batches.
        for start in range(0, len(args), 3 * 60):
            out = _osascript(WRITE_SCRIPT, args[start:start + 3 * 60], timeout=120)
            for line in out.splitlines():
                parts = line.split("\t")
                if parts[0] == "ok" and len(parts) >= 2:
                    report["ok"].append(parts[1])
                elif parts[0] == "error" and len(parts) >= 3:
                    report["errors"][parts[1]] = parts[2]
        return report

    # -- settings -----------------------------------------------------------
    def get_arrangement(self) -> str:
        return _osascript(GET_ARRANGEMENT).strip()

    def set_arrangement(self, value: str) -> None:
        """Only call after the user approved the change in the UI."""
        if value not in ("not arranged", "snap to grid"):
            raise ValueError(value)
        _osascript(SET_ARRANGEMENT, [value])

    def stacks_enabled(self) -> bool | None:
        """Desktop Stacks group icons and ignore manual positions."""
        settings = _read_defaults("com.apple.finder").get("DesktopViewSettings", {})
        group_by = settings.get("GroupBy")
        if group_by is None:
            return None
        return str(group_by).lower() not in ("none", "")

    def desktop_icons_hidden(self) -> bool:
        finder = _read_defaults("com.apple.finder")
        wm = _read_defaults("com.apple.WindowManager")
        return finder.get("CreateDesktop") is False or bool(wm.get("StandardHideDesktopIcons"))

    def screen_info(self) -> ScreenInfo:
        info = ScreenInfo()
        try:
            from AppKit import NSScreen

            screens = NSScreen.screens()
            main = screens[0]                      # the menu-bar screen = Finder origin
            frame, visible = main.frame(), main.visibleFrame()
            info.width, info.height = frame.size.width, frame.size.height
            info.visible_x = visible.origin.x - frame.origin.x
            info.visible_y = frame.size.height - (visible.origin.y + visible.size.height)
            info.visible_w, info.visible_h = visible.size.width, visible.size.height
            info.screens = len(screens)
            info.scale = float(main.backingScaleFactor())
        except Exception:
            pass
        dock = _read_defaults("com.apple.dock")
        info.dock_position = dock.get("orientation", "bottom")
        icon = _read_defaults("com.apple.finder").get("DesktopViewSettings", {}).get(
            "IconViewSettings", {})
        info.icon_size = int(icon.get("iconSize", info.icon_size))
        info.grid_spacing = int(icon.get("gridSpacing", info.grid_spacing))
        return info

    def check_desktop_access(self) -> str | None:
        """Return an explanation if the Desktop folder cannot be listed."""
        try:
            list(self.desktop.iterdir())
            return None
        except PermissionError:
            return DESKTOP_ACCESS_HELP
        except FileNotFoundError:
            return "No Desktop folder was found in your home folder."


class MockFinder:
    """In-memory Finder used by tests and demo mode."""

    is_mock = True
    shell_name = "Finder"
    permission_help = PERMISSION_HELP
    write_access_help = ""

    def __init__(self, desktop: Path, screen: ScreenInfo | None = None,
                 arrangement: str = "not arranged", stacks: bool = False,
                 deny: bool = False, override: dict[str, tuple[float, float]] | None = None):
        self.desktop = Path(desktop)
        self.screen = screen or ScreenInfo()
        self.arrangement = arrangement
        self.stacks = stacks
        self.deny = deny
        self.override = override or {}     # simulate Finder ignoring a request
        self.positions: dict[str, tuple[float, float]] = {}
        self._seed()

    def _seed(self) -> None:
        if not self.desktop.is_dir():
            return
        names = sorted(p.name for p in self.desktop.iterdir() if not p.name.startswith("."))
        cw, ch = self.screen.cell_size()
        rows = max(1, int(self.screen.visible_h // ch))
        # Scatter like a messy real desktop: column-major from the right edge.
        for i, name in enumerate(names):
            col, row = divmod(i, rows)
            x = self.screen.visible_w - cw / 2 - col * cw - (i % 3) * 7
            y = self.screen.visible_y + ch / 2 + row * ch + (i % 4) * 5
            self.positions.setdefault(name, (round(x), round(y)))

    @staticmethod
    def available() -> bool:
        return True

    def refresh(self) -> None:
        present = {p.name for p in self.desktop.iterdir() if not p.name.startswith(".")}
        self.positions = {k: v for k, v in self.positions.items() if k in present}
        self._seed()

    def read_positions(self) -> dict[str, tuple[float, float]]:
        if self.deny:
            raise FinderPermissionError(PERMISSION_HELP)
        self.refresh()
        return dict(self.positions)

    def set_positions(self, positions: dict[str, tuple[float, float]]) -> dict:
        if self.deny:
            raise FinderPermissionError(PERMISSION_HELP)
        report = {"ok": [], "errors": {}}
        for name, pos in positions.items():
            if name not in self.positions:
                report["errors"][name] = "No such item on the desktop"
                continue
            if self.arrangement.startswith("arranged") or self.stacks:
                continue                       # Finder silently ignores it
            self.positions[name] = self.override.get(name, (round(pos[0]), round(pos[1])))
            report["ok"].append(name)
        return report

    def get_arrangement(self) -> str:
        return self.arrangement

    def set_arrangement(self, value: str) -> None:
        self.arrangement = value

    def stacks_enabled(self) -> bool | None:
        return self.stacks

    def desktop_icons_hidden(self) -> bool:
        return False

    def screen_info(self) -> ScreenInfo:
        return self.screen

    def check_desktop_access(self) -> str | None:
        return None if not self.deny else DESKTOP_ACCESS_HELP
