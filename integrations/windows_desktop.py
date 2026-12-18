"""Windows desktop (File Explorer) integration.

The Windows counterpart of ``macos_finder.FinderBridge``, with the same interface.

* Desktop icon positions are read and written through the shell's documented
  ``IFolderView`` of the desktop window (``IShellWindows.FindWindowSW`` ->
  ``IServiceProvider`` -> ``IShellBrowser.QueryActiveShellView``). No other
  process's memory is touched and nothing is injected into Explorer.
* "Auto arrange icons" / "Align icons to grid" are read and changed through
  ``IFolderView2`` folder flags, and only when the UI has the user's approval.
* Screen geometry comes from ``GetMonitorInfo`` (work area excludes the taskbar) for
  every monitor, with per-monitor DPI awareness so all numbers are physical pixels,
  the same unit Explorer's desktop list view uses.

Which icons exist: the desktop view merges the user's Desktop folder (which may be
redirected, e.g. to OneDrive), the Public Desktop, and shell items such as Recycle
Bin and This PC. ``list_icons`` reports all of them, so the layout engine can place
(or at least avoid) every visible icon. Before v1.1 only items of the user's Desktop
folder were laid out; Public Desktop shortcuts and system icons kept their cells,
new positions were written on top of them, and Explorer (with Align to grid on)
pushed the colliding icons to other free cells, which scrambled the arrangement.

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
SHGDN_FORPARSING = 0x8000
SHGDN_NORMAL = 0x0000
SWC_DESKTOP = 8
SWFO_NEEDDISPATCH = 1
CSIDL_DESKTOP = 0

# Offset of the icon centre inside an item rectangle. Only needs to match between
# reading and writing; Explorer itself works with the rectangle's top-left.
_LABEL_GAP = 6


def public_desktop_dir() -> Path | None:
    """The Public (all users) Desktop, whose icons also appear on the desktop."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            from comtypes import GUID

            path = ctypes.c_wchar_p()
            folder_id = GUID("{C4AA340D-F20F-4863-AFEF-F87EF2E6BA25}")   # FOLDERID_PublicDesktop
            fn = ctypes.windll.shell32.SHGetKnownFolderPath
            fn.argtypes = [ctypes.POINTER(GUID), wintypes.DWORD, wintypes.HANDLE,
                           ctypes.POINTER(ctypes.c_wchar_p)]
            if fn(ctypes.byref(folder_id), 0, None, ctypes.byref(path)) == 0 and path.value:
                result = Path(path.value)
                ctypes.windll.ole32.CoTaskMemFree(path)
                return result
        except Exception:
            pass
        public = os.environ.get("PUBLIC")
        return Path(public) / "Desktop" if public else None
    return None


SYSTEM_ICON_NAMES = {
    "{645FF040-5081-101B-9F08-00AA002F954E}": "Recycle Bin",
    "{20D04FE0-3AEA-1069-A2D8-08002B30309D}": "This PC",
    "{59031A47-3F72-44A7-89C5-5595FE6B30EE}": "User's Files",
    "{F02C1A0D-BE21-4350-88B0-7367FC96EF3C}": "Network",
    "{5399E694-6CE5-4D6C-8FCE-1D8870FDCBA0}": "Control Panel",
    "{018D5C66-4533-4307-9B53-224DE2ED1FE6}": "OneDrive",
}


def classify_icon(key: str, full_path: str, user_desktop: Path,
                  public_desktop: Path | None) -> tuple[str, str]:
    """(source, kind) of a desktop item: source user/public/system."""
    if key.startswith("::") or not full_path or full_path.startswith("::"):
        return "system", "system"
    p = Path(full_path)
    try:
        parent = p.parent.resolve()
    except OSError:
        parent = p.parent
    source = "user"
    if public_desktop is not None:
        try:
            if parent == Path(public_desktop).resolve():
                source = "public"
        except OSError:
            pass
    suffix = p.suffix.lower()
    if suffix in (".lnk", ".url", ".appref-ms"):
        kind = "shortcut"
    elif suffix in (".exe", ".msi"):
        kind = "application"
    elif p.is_dir():
        kind = "folder"
    else:
        kind = "file"
    return source, kind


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
        _set_dpi_awareness()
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

    def _display_name(folder, pidl, flags: int) -> str | None:
        strret = _STRRET()
        try:
            folder.GetDisplayNameOf(pidl, flags, byref(strret))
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
        """(key, pidl) for every icon on the desktop, including Public Desktop items and
        shell items such as Recycle Bin. Caller frees the pidls.

        The key is the item's file name (``name.ext``) for files and folders, and the
        shell parsing name (``::{GUID}``) for system icons. A name present on both the
        user's and the Public Desktop gets a `` [Public]`` suffix for the public copy.
        """
        count = c_int()
        view.ItemCount(SVGIO_ALLVIEW, byref(count))
        items: list[tuple[str, int]] = []
        seen: set[str] = set()
        _ITEM_INFO.clear()
        public = public_desktop_dir()
        user = user_desktop_dir()
        for i in range(count.value):
            pidl = _PIDL()
            try:
                view.Item(i, byref(pidl))
            except Exception:
                continue
            name = _item_name(folder, pidl)
            if name is None:
                _ole32.CoTaskMemFree(pidl)
                continue
            full = _display_name(folder, pidl, SHGDN_FORPARSING) or ""
            label = _display_name(folder, pidl, SHGDN_NORMAL) or name
            source, kind = classify_icon(name, full, user, public)
            if name.startswith("::"):
                label = SYSTEM_ICON_NAMES.get(name.strip(":").upper(), label)
            key = name
            if key.lower() in seen:
                key = f"{name} [Public]" if source == "public" else f"{name} [{i}]"
            seen.add(key.lower())
            _ITEM_INFO[key] = (label, source, kind)
            items.append((key, pidl))
        return items

    _ITEM_INFO: dict[str, tuple[str, str, str]] = {}


def _set_dpi_awareness() -> None:
    """Per-monitor DPI awareness for this thread: all coordinates in physical pixels,
    like Explorer's desktop list view. Qt already sets it for the process; worker
    threads and tests set it here."""
    try:
        import ctypes

        ctypes.windll.user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        pass


def _monitors() -> list[dict]:
    """Every monitor: rect, work rect, DPI scale, primary flag (physical pixels)."""
    import ctypes
    from ctypes import wintypes

    _set_dpi_awareness()

    class MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]

    user32 = ctypes.windll.user32
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFO)]
    found: list[dict] = []
    proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
                                   ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    def cb(hmon, _hdc, _rect, _lp):
        info = MONITORINFO(cbSize=ctypes.sizeof(MONITORINFO))
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            scale = 1.0
            try:
                dx, dy = ctypes.c_uint(), ctypes.c_uint()
                if ctypes.windll.shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx),
                                                         ctypes.byref(dy)) == 0:
                    scale = dx.value / 96.0
            except Exception:
                pass
            m, w = info.rcMonitor, info.rcWork
            found.append({"rect": (m.left, m.top, m.right, m.bottom),
                          "work": (w.left, w.top, w.right, w.bottom),
                          "scale": scale, "primary": bool(info.dwFlags & 1)})
        return True

    user32.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.c_void_p, proc_type,
                                           wintypes.LPARAM]
    user32.EnumDisplayMonitors(None, None, proc_type(cb), 0)
    found.sort(key=lambda m: (not m["primary"], m["rect"][0], m["rect"][1]))
    return found


def _work_area() -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], float, int]:
    """(monitor rect, work rect, scale, monitor count) of the primary display."""
    mons = _monitors()
    if not mons:
        raise FinderError("No display found")
    p = mons[0]
    return p["rect"], p["work"], p["scale"], len(mons)


def taskbar_edge(rect: tuple[int, int, int, int], work: tuple[int, int, int, int]) -> str:
    (ml, mt, mr, mb), (wl, wt, wr, wb) = rect, work
    if wt > mt:
        return "top"
    if wl > ml:
        return "left"
    if wr < mr:
        return "right"
    return "bottom"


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

    def list_icons(self) -> list[dict]:
        """Every icon on the desktop: key, label, source (user/public/system), kind and
        current centre position. Used so the layout covers all visible icons."""
        view, folder = _desktop_view()
        cw, _, icon = self._metrics(view)
        out = []
        items = _items(view, folder)
        try:
            for key, pidl in items:
                pt = _POINT()
                try:
                    view.GetItemPosition(pidl, byref(pt))
                    pos = self._to_centre(pt.x, pt.y, cw, icon)
                except Exception:
                    pos = None
                label, source, kind = _ITEM_INFO.get(key, (key, "user", "file"))
                out.append({"key": key, "label": label, "source": source, "kind": kind,
                            "position": pos})
        finally:
            for _, pidl in items:
                _ole32.CoTaskMemFree(pidl)
        return out

    def set_positions(self, positions: dict[str, tuple[float, float]]) -> dict:
        """Move icons in one SelectAndPositionItems call.

        Moving icons one by one made Explorer (with Align to grid on) bump an icon
        whose target cell was still occupied by an icon that had not moved yet; a
        single batched call places them all at once. Icons that still did not land
        are retried individually once.
        """
        view, folder = _desktop_view()
        cw, _, icon = self._metrics(view)
        report = {"ok": [], "errors": {}}
        items = _items(view, folder)
        try:
            by_name: dict[str, int] = {}
            for name, pidl in items:
                by_name.setdefault(name, pidl)
            names, pidls, points = [], [], []
            for name, (x, y) in positions.items():
                pidl = by_name.get(name)
                if pidl is None:
                    report["errors"][name] = "No such item on the desktop"
                    continue
                px, py = self._to_corner(x, y, cw, icon)
                names.append(name)
                pidls.append(pidl)
                points.append(_POINT(px, py))
            if names:
                arr_pidl = (_PIDL * len(pidls))(*pidls)
                arr_pt = (_POINT * len(points))(*points)
                try:
                    view.SelectAndPositionItems(len(pidls), arr_pidl, arr_pt, SVSI_POSITIONITEM)
                except Exception:
                    pass                        # fall back to one-by-one below
                for name, pidl, pt in zip(names, pidls, points):
                    cur = _POINT()
                    try:
                        view.GetItemPosition(pidl, byref(cur))
                        if abs(cur.x - pt.x) <= 2 and abs(cur.y - pt.y) <= 2:
                            report["ok"].append(name)
                            continue
                        view.SelectAndPositionItems(1, (_PIDL * 1)(pidl), (_POINT * 1)(pt),
                                                    SVSI_POSITIONITEM)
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
        mons = _monitors()
        if not mons:
            raise FinderError("No display found")
        primary = mons[0]
        (ml, mt, mr, mb), (wl, wt, wr, wb) = primary["rect"], primary["work"]
        scale, screens = primary["scale"], len(mons)
        vx, vy = _virtual_origin()
        # List-view coordinates start at the top-left of the virtual screen.
        info.width, info.height = mr - vx, mb - vy
        info.visible_x, info.visible_y = wl - vx, wt - vy
        info.visible_w, info.visible_h = wr - wl, wb - wt
        info.screens, info.scale = screens, scale
        info.dock_position = taskbar_edge(primary["rect"], primary["work"])
        # Other monitors' work areas: used when the main screen is full, and so icons
        # that already sit there are not treated as off-screen.
        info.extra_areas = [(m["work"][0] - vx, m["work"][1] - vy,
                             m["work"][2] - m["work"][0], m["work"][3] - m["work"][1])
                            for m in mons[1:]]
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
