"""Windows desktop (File Explorer) integration.

The Windows counterpart of ``macos_finder.FinderBridge``, with the same interface.

* Desktop icon positions are read and written through the shell's documented
  ``IFolderView`` of the desktop window (``IShellWindows.FindWindowSW`` ->
  ``IServiceProvider`` -> ``IShellBrowser.QueryActiveShellView``). No other
  process's memory is touched and nothing is injected into Explorer.
* "Auto arrange icons" / "Align icons to grid" are read and changed through
  ``IFolderView2`` folder flags, and only when the UI has the user's approval.
* Screen geometry comes from ``GetMonitorInfo`` (work area excludes the taskbar).

Coordinates: Explorer reports the *top-left* of each item in the desktop list
view's client area (physical pixels, origin at the top-left of the virtual
screen). The layout engine works with icon *centres*, so positions are
converted with the cell size Explorer reports (``IFolderView.GetSpacing``).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

from core.layout_engine import ScreenInfo
from integrations.macos_finder import FinderError, FinderPermissionError

PERMISSION_HELP = (
    "SmartDesk AI could not talk to the Windows desktop (File Explorer) to read or move "
    "desktop icons.\n\n"
    "Make sure File Explorer is running and the desktop is showing icons "
    "(right-click the desktop → View → Show desktop icons), then try again. "
    "If SmartDesk AI runs as administrator while Explorer does not, start it normally."
)
DESKTOP_ACCESS_HELP = (
    "SmartDesk AI could not read your Desktop folder.\n\n"
    "If Windows Security → Virus & threat protection → Ransomware protection → "
    "Controlled folder access is on, add SmartDesk AI under “Allow an app through "
    "Controlled folder access”."
)
WRITE_ACCESS_HELP = (
    "Windows blocked the change. If Controlled folder access is on (Windows Security → "
    "Virus & threat protection → Ransomware protection), allow SmartDesk AI through it, "
    "or close any program that has the file open, then try again."
)

AUTO_ARRANGE_LABEL = "arranged automatically (Auto arrange icons)"

# FOLDERFLAGS
FWF_AUTOARRANGE = 0x00000001
FWF_NOICONS = 0x00001000
FWF_SNAPTOGRID = 0x00080000

SVGIO_ALLVIEW = 0x00000002
SVSI_POSITIONITEM = 0x00000080
SHGDN_INFOLDER_FORPARSING = 0x8001
SWC_DESKTOP = 8
SWFO_NEEDDISPATCH = 1
CSIDL_DESKTOP = 0

# Offset of the icon centre inside an item rectangle. Only needs to match between
# reading and writing; Explorer itself works with the rectangle's top-left.
_LABEL_GAP = 6


def user_desktop_dir() -> Path:
    """The real Desktop folder (follows OneDrive / folder redirection)."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            from comtypes import GUID

            path = ctypes.c_wchar_p()
            folder_id = GUID("{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}")   # FOLDERID_Desktop
            fn = ctypes.windll.shell32.SHGetKnownFolderPath
            fn.argtypes = [ctypes.POINTER(GUID), wintypes.DWORD, wintypes.HANDLE,
                           ctypes.POINTER(ctypes.c_wchar_p)]
            if fn(ctypes.byref(folder_id), 0, None, ctypes.byref(path)) == 0 and path.value:
                result = Path(path.value)
                ctypes.windll.ole32.CoTaskMemFree(path)
                return result
        except Exception:
            pass
        profile = os.environ.get("USERPROFILE")
        if profile:
            return Path(profile) / "Desktop"
    return Path.home() / "Desktop"


# ----------------------------------------------------------------------------- COM
if sys.platform == "win32":
    import ctypes
    from ctypes import POINTER, Structure, Union, byref, c_char, c_int, c_uint, c_void_p
    from ctypes import wintypes

    import comtypes
    from comtypes import GUID, HRESULT, STDMETHOD, IUnknown
    from comtypes.automation import VARIANT, IDispatch

    _PIDL = c_void_p

    class _POINT(Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class _STRRET_U(Union):
        _fields_ = [("pOleStr", c_void_p), ("uOffset", c_uint), ("cStr", c_char * 260)]

    class _STRRET(Structure):
        _fields_ = [("uType", c_uint), ("u", _STRRET_U)]

    def _slots(*names: str) -> list:
        """Vtable placeholders for methods SmartDesk AI never calls (order matters)."""
        return [STDMETHOD(HRESULT, n, []) for n in names]

    class IShellWindows(IDispatch):
        _iid_ = GUID("{85CB6900-4D95-11CF-960C-0080C7F4EE85}")
        _methods_ = _slots("get_Count", "Item", "_NewEnum", "Register", "RegisterPending",
                           "Revoke", "OnNavigate", "OnActivated") + [
            STDMETHOD(HRESULT, "FindWindowSW",
                      [POINTER(VARIANT), POINTER(VARIANT), c_int, POINTER(wintypes.LONG),
                       c_int, POINTER(POINTER(IDispatch))]),
        ] + _slots("OnCreated", "ProcessAttachDetach")

    class IServiceProvider(IUnknown):
        _iid_ = GUID("{6D5140C1-7436-11CE-8034-00AA006009FA}")
        _methods_ = [STDMETHOD(HRESULT, "QueryService",
                               [POINTER(GUID), POINTER(GUID), POINTER(POINTER(IUnknown))])]

    class IShellBrowser(IUnknown):            # IOleWindow methods first
        _iid_ = GUID("{000214E2-0000-0000-C000-000000000046}")
        _methods_ = _slots("GetWindow", "ContextSensitiveHelp", "InsertMenusSB", "SetMenuSB",
                           "RemoveMenusSB", "SetStatusTextSB", "EnableModelessSB",
                           "TranslateAcceleratorSB", "BrowseObject", "GetViewStateStream",
                           "GetControlWindow", "SendControlMsg") + [
            STDMETHOD(HRESULT, "QueryActiveShellView", [POINTER(POINTER(IUnknown))]),
        ] + _slots("OnViewWindowActive", "SetToolbarItems")

    class IShellFolder(IUnknown):
        _iid_ = GUID("{000214E6-0000-0000-C000-000000000046}")
        _methods_ = _slots("ParseDisplayName", "EnumObjects", "BindToObject", "BindToStorage",
                           "CompareIDs", "CreateViewObject", "GetAttributesOf",
                           "GetUIObjectOf") + [
            STDMETHOD(HRESULT, "GetDisplayNameOf", [_PIDL, wintypes.DWORD, POINTER(_STRRET)]),
        ] + _slots("SetNameOf")

    class IFolderView(IUnknown):
        _iid_ = GUID("{CDE725B0-CCC9-4519-917E-325D72FAB4CE}")
        _methods_ = _slots("GetCurrentViewMode", "SetCurrentViewMode") + [
            STDMETHOD(HRESULT, "GetFolder", [POINTER(GUID), POINTER(POINTER(IUnknown))]),
            STDMETHOD(HRESULT, "Item", [c_int, POINTER(_PIDL)]),
            STDMETHOD(HRESULT, "ItemCount", [c_uint, POINTER(c_int)]),
        ] + _slots("Items", "GetSelectionMarkedItem", "GetFocusedItem") + [
            STDMETHOD(HRESULT, "GetItemPosition", [_PIDL, POINTER(_POINT)]),
            STDMETHOD(HRESULT, "GetSpacing", [POINTER(_POINT)]),
        ] + _slots("GetDefaultSpacing", "GetAutoArrange", "SelectItem") + [
            STDMETHOD(HRESULT, "SelectAndPositionItems",
                      [c_uint, POINTER(_PIDL), POINTER(_POINT), wintypes.DWORD]),
        ]

    class IFolderView2(IFolderView):
        _iid_ = GUID("{1AF3A467-214F-4298-908E-06B03E0B39F9}")
        _methods_ = _slots("SetGroupBy", "GetGroupBy", "SetViewProperty", "GetViewProperty",
                           "SetTileViewProperties", "SetExtendedTileViewProperties",
                           "SetText") + [
            STDMETHOD(HRESULT, "SetCurrentFolderFlags", [wintypes.DWORD, wintypes.DWORD]),
            STDMETHOD(HRESULT, "GetCurrentFolderFlags", [POINTER(wintypes.DWORD)]),
        ] + _slots("GetSortColumnCount", "SetSortColumns", "GetSortColumns", "GetItem",
                   "GetVisibleItem", "GetSelectedItem", "GetSelection", "GetSelectionState",
                   "InvokeVerbOnSelection", "SetViewModeAndIconSize") + [
            STDMETHOD(HRESULT, "GetViewModeAndIconSize", [POINTER(c_int), POINTER(c_int)]),
        ] + _slots("SetGroupSubsetCount", "GetGroupSubsetCount", "SetRedraw",
                   "IsMoveInSameFolder", "DoRename")

    _CLSID_ShellWindows = GUID("{9BA05972-F6A8-11CF-A442-00A0C90A8F39}")
    _SID_STopLevelBrowser = GUID("{4C96BE40-915C-11CF-99D3-00AA004AE837}")

    _ole32 = ctypes.windll.ole32
    _ole32.CoTaskMemFree.argtypes = [c_void_p]
    _shlwapi = ctypes.windll.shlwapi
    _shlwapi.StrRetToStrW.argtypes = [POINTER(_STRRET), _PIDL, POINTER(ctypes.c_wchar_p)]

    def _co_init() -> None:
        """Worker threads need their own COM apartment."""
        try:
            comtypes.CoInitializeEx(comtypes.COINIT_APARTMENTTHREADED)
        except OSError:
            pass                                # already initialised on this thread

    def _desktop_view():
        """Return (IFolderView2, IShellFolder) for the desktop window."""
        _co_init()
        try:
            windows = comtypes.CoCreateInstance(_CLSID_ShellWindows, interface=IShellWindows,
                                                clsctx=comtypes.CLSCTX_ALL)
            loc, root = VARIANT(CSIDL_DESKTOP), VARIANT()
            hwnd = wintypes.LONG()
            disp = POINTER(IDispatch)()
            windows.FindWindowSW(byref(loc), byref(root), SWC_DESKTOP, byref(hwnd),
                                 SWFO_NEEDDISPATCH, byref(disp))
            if not disp:
                raise FinderPermissionError(PERMISSION_HELP)
            provider = disp.QueryInterface(IServiceProvider)
            unk = POINTER(IUnknown)()
            provider.QueryService(byref(_SID_STopLevelBrowser), byref(IShellBrowser._iid_),
                                  byref(unk))
            browser = unk.QueryInterface(IShellBrowser)
            view_unk = POINTER(IUnknown)()
            browser.QueryActiveShellView(byref(view_unk))
            view = view_unk.QueryInterface(IFolderView2)
            folder_unk = POINTER(IUnknown)()
            view.GetFolder(byref(IShellFolder._iid_), byref(folder_unk))
            return view, folder_unk.QueryInterface(IShellFolder)
        except FinderPermissionError:
            raise
        except Exception as exc:                # COMError / OSError from the shell
            raise FinderError(f"Windows desktop is unavailable: {exc}") from exc

    def _item_name(folder, pidl) -> str | None:
        strret = _STRRET()
        try:
            folder.GetDisplayNameOf(pidl, SHGDN_INFOLDER_FORPARSING, byref(strret))
        except Exception:
            return None
        out = ctypes.c_wchar_p()
        if _shlwapi.StrRetToStrW(byref(strret), pidl, byref(out)) != 0:
            return None
        try:
            return out.value
        finally:
            _ole32.CoTaskMemFree(out)

    def _items(view, folder) -> list[tuple[str, int]]:
        """(name, pidl) for every desktop item. Caller frees the pidls."""
        count = c_int()
        view.ItemCount(SVGIO_ALLVIEW, byref(count))
        items = []
        for i in range(count.value):
            pidl = _PIDL()
            try:
                view.Item(i, byref(pidl))
            except Exception:
                continue
            name = _item_name(folder, pidl)
            if name is None or name.startswith("::"):     # virtual items (This PC, Recycle Bin)
                _ole32.CoTaskMemFree(pidl)
                continue
            items.append((name, pidl))
        return items


def _work_area() -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], float, int]:
    """(monitor rect, work rect, scale, monitor count) of the primary display."""
    import ctypes
    from ctypes import wintypes

    class MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]

    user32 = ctypes.windll.user32
    user32.MonitorFromPoint.restype = wintypes.HMONITOR
    user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFO)]
    hmon = user32.MonitorFromPoint(wintypes.POINT(0, 0), 1)       # MONITOR_DEFAULTTOPRIMARY
    info = MONITORINFO(cbSize=ctypes.sizeof(MONITORINFO))
    user32.GetMonitorInfoW(hmon, ctypes.byref(info))
    m, w = info.rcMonitor, info.rcWork
    scale = 1.0
    try:
        dx, dy = ctypes.c_uint(), ctypes.c_uint()
        if ctypes.windll.shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0:
            scale = dx.value / 96.0
    except Exception:
        pass
    screens = user32.GetSystemMetrics(80) or 1                     # SM_CMONITORS
    return (m.left, m.top, m.right, m.bottom), (w.left, w.top, w.right, w.bottom), scale, screens


def _virtual_origin() -> tuple[int, int]:
    import ctypes

    user32 = ctypes.windll.user32
    return user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)   # SM_X/YVIRTUALSCREEN


def _icons_hidden_in_registry() -> bool:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Explorer\Advanced") as k:
            return winreg.QueryValueEx(k, "HideIcons")[0] == 1
    except OSError:
        return False


class WindowsDesktopBridge:
    """Real Windows desktop integration (Windows 10/11 only)."""

    is_mock = False
    shell_name = "File Explorer"
    permission_help = PERMISSION_HELP
    write_access_help = WRITE_ACCESS_HELP

    def __init__(self) -> None:
        self.desktop = user_desktop_dir()
        self._cell: tuple[int, int] | None = None
        self._icon = 48

    @staticmethod
    def available() -> bool:
        return sys.platform == "win32"

    # -- geometry helpers -----------------------------------------------------
    def _metrics(self, view) -> tuple[int, int, int]:
        spacing = _POINT()
        try:
            view.GetSpacing(byref(spacing))
        except Exception:
            spacing.x, spacing.y = 0, 0
        mode, icon = c_int(), c_int()
        try:
            view.GetViewModeAndIconSize(byref(mode), byref(icon))
        except Exception:
            icon.value = 48
        scale = _work_area()[2]
        icon_px = int(round((icon.value or 48) * scale))
        cw = spacing.x or int(icon_px * 1.6)
        ch = spacing.y or int(icon_px * 1.9)
        self._cell, self._icon = (cw, ch), icon_px
        return cw, ch, icon_px

    def _to_centre(self, x: int, y: int, cw: int, icon: int) -> tuple[float, float]:
        return float(x + cw / 2), float(y + icon / 2 + _LABEL_GAP)

    def _to_corner(self, cx: float, cy: float, cw: int, icon: int) -> tuple[int, int]:
        # Round half up: the layout grid already rounds centres to whole pixels.
        return (int(math.floor(cx - cw / 2 + 0.5)),
                int(math.floor(cy - icon / 2 - _LABEL_GAP + 0.5)))

    # -- positions ------------------------------------------------------------
    def read_positions(self) -> dict[str, tuple[float, float]]:
        view, folder = _desktop_view()
        cw, _, icon = self._metrics(view)
        positions: dict[str, tuple[float, float]] = {}
        items = _items(view, folder)
        try:
            for name, pidl in items:
                pt = _POINT()
                try:
                    view.GetItemPosition(pidl, byref(pt))
                except Exception:
                    continue
                # A name on both the user's and the Public Desktop: keep the first.
                positions.setdefault(name, self._to_centre(pt.x, pt.y, cw, icon))
        finally:
            for _, pidl in items:
                _ole32.CoTaskMemFree(pidl)
        return positions

    def set_positions(self, positions: dict[str, tuple[float, float]]) -> dict:
        view, folder = _desktop_view()
        cw, _, icon = self._metrics(view)
        report = {"ok": [], "errors": {}}
        items = _items(view, folder)
        try:
            by_name: dict[str, int] = {}
            for name, pidl in items:
                by_name.setdefault(name, pidl)
            for name, (x, y) in positions.items():
                pidl = by_name.get(name)
                if pidl is None:
                    report["errors"][name] = "No such item on the desktop"
                    continue
                px, py = self._to_corner(x, y, cw, icon)
                arr_pidl = (_PIDL * 1)(pidl)
                arr_pt = (_POINT * 1)(_POINT(px, py))
                try:
                    view.SelectAndPositionItems(1, arr_pidl, arr_pt, SVSI_POSITIONITEM)
                    report["ok"].append(name)
                except Exception as exc:
                    report["errors"][name] = str(exc)
        finally:
            for _, pidl in items:
                _ole32.CoTaskMemFree(pidl)
        return report

    # -- settings -------------------------------------------------------------
    def _flags(self) -> int:
        view, _ = _desktop_view()
        flags = wintypes.DWORD()
        view.GetCurrentFolderFlags(byref(flags))
        return flags.value

    def get_arrangement(self) -> str:
        flags = self._flags()
        if flags & FWF_AUTOARRANGE:
            return AUTO_ARRANGE_LABEL
        return "snap to grid" if flags & FWF_SNAPTOGRID else "not arranged"

    def set_arrangement(self, value: str) -> None:
        """Only call after the user approved the change in the UI.

        "not arranged" turns off Auto arrange icons (Align icons to grid is kept);
        "snap to grid" also turns on Align icons to grid.
        """
        if value not in ("not arranged", "snap to grid"):
            raise ValueError(value)
        view, _ = _desktop_view()
        if value == "not arranged":
            view.SetCurrentFolderFlags(FWF_AUTOARRANGE, 0)
        else:
            view.SetCurrentFolderFlags(FWF_AUTOARRANGE | FWF_SNAPTOGRID, FWF_SNAPTOGRID)

    def stacks_enabled(self) -> bool | None:
        return False                            # Windows has no Desktop Stacks

    def desktop_icons_hidden(self) -> bool:
        try:
            return bool(self._flags() & FWF_NOICONS)
        except Exception:
            return _icons_hidden_in_registry()

    def screen_info(self) -> ScreenInfo:
        info = ScreenInfo()
        (ml, mt, mr, mb), (wl, wt, wr, wb), scale, screens = _work_area()
        vx, vy = _virtual_origin()
        # List-view coordinates start at the top-left of the virtual screen.
        info.width, info.height = mr - vx, mb - vy
        info.visible_x, info.visible_y = wl - vx, wt - vy
        info.visible_w, info.visible_h = wr - wl, wb - wt
        info.screens, info.scale = screens, scale
        if wt > mt:
            info.dock_position = "top"
        elif wl > ml:
            info.dock_position = "left"
        elif wr < mr:
            info.dock_position = "right"
        else:
            info.dock_position = "bottom"
        info.dock_label, info.menu_bar_label = "Taskbar", ""
        try:
            view, _ = _desktop_view()
            cw, ch, icon = self._metrics(view)
            info.icon_size, info.cell_w, info.cell_h = icon, cw, ch
        except Exception:
            info.icon_size = int(round(48 * scale))
        # Explorer's grid starts at the work-area corner; no extra margin keeps
        # our cells on Explorer's grid so "Align icons to grid" does not shift them.
        info.margin = 0
        return info

    def check_desktop_access(self) -> str | None:
        try:
            list(self.desktop.iterdir())
            return None
        except PermissionError:
            return DESKTOP_ACCESS_HELP
        except FileNotFoundError:
            return "No Desktop folder was found for your account."
