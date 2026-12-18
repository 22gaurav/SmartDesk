"""Windows support: pure logic runs everywhere, Explorer calls only on Windows."""
import sys

import pytest

from core.folder_namer import validate_name
from core.layout_engine import LayoutItem, ScreenInfo, compute_layout, make_grid
from core.scanner import is_hidden


def win_screen():
    # 1920x1080 at 100 %, taskbar 48 px at the bottom, Explorer cell 75 x 100.
    return ScreenInfo(width=1920, height=1080, visible_x=0, visible_y=0, visible_w=1920,
                      visible_h=1032, icon_size=48, scale=1.0, cell_w=75, cell_h=100,
                      margin=0, dock_label="Taskbar", menu_bar_label="")


def test_screen_reported_cell_size_and_margin_are_used():
    s = win_screen()
    assert s.cell_size() == (75.0, 100.0)
    grid = make_grid(s)
    assert (grid.origin_x, grid.origin_y) == (0, 0)
    assert grid.cols == 1920 // 75 and grid.rows == 1032 // 100


def test_mac_defaults_unchanged():
    s = ScreenInfo()
    assert s.cell_size() == (max(80.0, 64 + 54 * 0.75), max(90.0, 64 + 54 * 0.75 + 12))
    assert make_grid(s).origin_x == 12


def test_layout_lands_on_explorer_grid():
    """Converted to Explorer's top-left corners, every icon sits exactly on a grid cell."""
    from integrations.windows_desktop import WindowsDesktopBridge

    s = win_screen()
    items = [LayoutItem(f"file{i}.pdf", "file", group="Docs") for i in range(30)]
    res = compute_layout(items, s, "Category")
    bridge = WindowsDesktopBridge.__new__(WindowsDesktopBridge)
    for name, (cx, cy) in res.positions.items():
        x, y = bridge._to_corner(cx, cy, 75, 48)
        # Within one pixel of an Explorer grid corner (centres are rounded to pixels).
        assert min(x % 75, 75 - x % 75) <= 1 and min(y % 100, 100 - y % 100) <= 1, (name, x, y)
        bx, by = bridge._to_centre(x, y, 75, 48)
        assert abs(bx - cx) <= 1 and abs(by - cy) <= 1


@pytest.mark.parametrize("name", ["CON", "con.txt", "Aux", "COM1", "lpt9.log", "NUL"])
def test_windows_reserved_folder_names_rejected(name):
    assert validate_name(name) is None


def test_normal_names_still_valid():
    assert validate_name("Console Logs") == "Console Logs"
    assert validate_name("Computer Science") == "Computer Science"


def test_windows_system_files_hidden():
    assert is_hidden("desktop.ini") and is_hidden("Thumbs.db") and is_hidden("$RECYCLE.BIN")

    class St:
        st_flags = 0
        st_file_attributes = 0x2          # FILE_ATTRIBUTE_HIDDEN

    assert is_hidden("notes.txt", St())
    St.st_file_attributes = 0x20          # FILE_ATTRIBUTE_ARCHIVE only
    assert not is_hidden("notes.txt", St())


def test_windows_data_dirs(monkeypatch, tmp_path):
    import storage.database as database

    monkeypatch.delenv("SMARTDESK_DATA_DIR", raising=False)
    monkeypatch.setattr(database.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    assert database.app_support_dir() == tmp_path / "Roaming" / "SmartDeskAI"
    assert database.cache_dir() == tmp_path / "Local" / "SmartDeskAI" / "Cache"
    assert database.log_dir() == tmp_path / "Local" / "SmartDeskAI" / "Logs"


def test_platform_bridge_selection():
    from integrations import desktop

    if sys.platform == "win32":
        assert desktop.native_bridge().shell_name == "File Explorer"
    elif sys.platform == "darwin":
        assert desktop.native_bridge().shell_name == "Finder"
    else:
        assert not desktop.native_supported()


# ----------------------------------------------------------------------------- real Windows
win_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


@win_only
def test_safe_rename_never_replaces_on_windows(tmp_path):
    from core.undo_manager import safe_rename

    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("a")
    b.write_text("b")
    with pytest.raises(FileExistsError):
        safe_rename(a, b)
    assert b.read_text() == "b" and a.exists()
    safe_rename(a, tmp_path / "c.txt")
    assert (tmp_path / "c.txt").read_text() == "a" and not a.exists()


@win_only
def test_desktop_dir_and_screen_info():
    from integrations.windows_desktop import WindowsDesktopBridge, user_desktop_dir

    assert user_desktop_dir().is_dir()
    info = WindowsDesktopBridge().screen_info()
    assert info.visible_w > 0 and info.visible_h > 0 and info.scale >= 1.0


@win_only
def test_credential_manager_round_trip(monkeypatch):
    import uuid

    from integrations import llm_client

    monkeypatch.setattr(llm_client, "KEYCHAIN_ACCOUNT", f"it-{uuid.uuid4().hex[:6]}")
    try:
        llm_client.save_api_key("sk-test-123")
        assert llm_client.load_api_key() == "sk-test-123"
    finally:
        llm_client.delete_api_key()
    assert llm_client.load_api_key() is None


@win_only
def test_explorer_desktop_round_trip(tmp_path):
    """Reads icon positions from Explorer; moves one test icon only with SMARTDESK_WIN_IT_WRITE=1."""
    import os
    import time

    from integrations.macos_finder import FinderError
    from integrations.windows_desktop import WindowsDesktopBridge

    bridge = WindowsDesktopBridge()
    try:
        bridge.get_arrangement()
        positions = bridge.read_positions()
    except FinderError as exc:
        pytest.skip(f"No interactive Explorer desktop here: {exc}")
    assert isinstance(positions, dict)
    if os.environ.get("SMARTDESK_WIN_IT_WRITE") != "1":
        return
    probe = bridge.desktop / f"smartdesk-it-{os.getpid()}.txt"
    probe.write_text("SmartDesk AI integration test")
    try:
        for _ in range(20):
            positions = bridge.read_positions()
            if probe.name in positions:
                break
            time.sleep(0.5)
        assert probe.name in positions
        bridge.set_arrangement("not arranged")
        screen = bridge.screen_info()
        grid = make_grid(screen)
        target = grid.center(2, 2)
        report = bridge.set_positions({probe.name: target})
        assert probe.name in report["ok"], report
        got = bridge.read_positions()[probe.name]
        assert abs(got[0] - target[0]) <= 12 and abs(got[1] - target[1]) <= 12, (got, target)
    finally:
        probe.unlink()


# ----------------------------------------------------------------------------- v1.1 layout fix
def test_public_and_system_icons_are_laid_out_and_never_overlapped():
    """Root cause of the broken Windows arrangement: icons that are not in the user's
    Desktop folder (Public Desktop shortcuts, Recycle Bin) were left out of the layout,
    so new positions landed on their cells. They are now part of the layout."""
    from core.layout_engine import desktop_extras, find_overlaps

    s = win_screen()
    cw, ch = s.cell_size()
    grid = make_grid(s)
    # Recycle Bin and a public shortcut sit in the cells the layout fills first.
    extras = desktop_extras({"report.pdf"}, [
        {"key": "::{645FF040-5081-101B-9F08-00AA002F954E}", "label": "Recycle Bin",
         "source": "system", "kind": "system", "position": grid.center(0, 0)},
        {"key": "Microsoft Edge.lnk", "label": "Microsoft Edge", "source": "public",
         "kind": "shortcut", "position": grid.center(0, 1)},
        {"key": "report.pdf", "label": "report", "source": "user", "kind": "file",
         "position": grid.center(5, 5)},                     # already scanned: not duplicated
    ])
    assert [e.name for e in extras] == ["::{645FF040-5081-101B-9F08-00AA002F954E}",
                                        "Microsoft Edge.lnk"]
    items = [LayoutItem(f"app{i}.lnk", "shortcut", "Applications") for i in range(6)]
    items += [LayoutItem(f"doc{i}.pdf", "file", "Docs") for i in range(10)]
    items += extras
    res = compute_layout(items, s, "Clean")
    assert set(res.positions) == {i.name for i in items}
    assert not find_overlaps(res.positions, cw, ch)
    # System icons come first, like Windows' own arrangement.
    assert res.positions["::{645FF040-5081-101B-9F08-00AA002F954E}"] == grid.center(0, 0)


def test_kept_icons_off_screen_are_moved_back():
    from core.layout_engine import find_overlaps

    s = win_screen()
    items = [LayoutItem("lost.lnk", "shortcut", "Applications", position=(5000, 4000),
                        pinned=True),
             LayoutItem("ok.pdf", "file", "Docs", position=(300, 300), selected=False)]
    res = compute_layout(items, s, "Clean")
    assert s.on_screen(res.positions["lost.lnk"])
    assert res.positions["ok.pdf"] == (300, 300)
    assert not find_overlaps(res.positions, *s.cell_size())


def test_overflow_goes_to_second_monitor():
    from core.layout_engine import find_overlaps

    s = win_screen()
    s.extra_areas = [(1920, 0, 1280, 984)]        # second monitor to the right
    cols, rows = make_grid(s).cols, make_grid(s).rows
    items = [LayoutItem(f"f{i}.txt", "file", "Docs") for i in range(cols * rows + 15)]
    res = compute_layout(items, s, "Compact")
    assert not res.overflow
    on_second = [p for p in res.positions.values() if p[0] > 1920]
    assert len(on_second) == 15
    assert all(s.on_screen(p) for p in res.positions.values())
    assert not find_overlaps(res.positions, *s.cell_size())


def test_taskbar_edge_and_icon_classification(tmp_path):
    from integrations.windows_desktop import classify_icon, taskbar_edge

    assert taskbar_edge((0, 0, 1920, 1080), (0, 0, 1920, 1032)) == "bottom"
    assert taskbar_edge((0, 0, 1920, 1080), (0, 48, 1920, 1080)) == "top"
    assert taskbar_edge((0, 0, 1920, 1080), (60, 0, 1920, 1080)) == "left"
    assert taskbar_edge((0, 0, 1920, 1080), (0, 0, 1860, 1080)) == "right"
    user, public = tmp_path / "OneDrive" / "Desktop", tmp_path / "Public" / "Desktop"
    user.mkdir(parents=True)
    public.mkdir(parents=True)
    (user / "Projects").mkdir()
    assert classify_icon("::{645FF040-5081-101B-9F08-00AA002F954E}", "::{645FF040}", user,
                         public) == ("system", "system")
    assert classify_icon("Edge.lnk", str(public / "Edge.lnk"), user, public) == ("public", "shortcut")
    assert classify_icon("Projects", str(user / "Projects"), user, public) == ("user", "folder")
    assert classify_icon("setup.exe", str(user / "setup.exe"), user, public) == ("user", "application")


@win_only
def test_explorer_lists_every_visible_icon():
    from integrations.macos_finder import FinderError
    from integrations.windows_desktop import WindowsDesktopBridge

    bridge = WindowsDesktopBridge()
    try:
        icons = bridge.list_icons()
    except FinderError as exc:
        pytest.skip(f"No interactive Explorer desktop here: {exc}")
    keys = {i["key"] for i in icons}
    names = set(bridge.read_positions())
    assert names == keys                         # positions cover system/public icons too
    files = {p.name for p in bridge.desktop.iterdir()
             if not p.name.startswith(".") and p.name.lower() != "desktop.ini"}
    assert files <= keys | {f + " [Public]" for f in files}
    print("desktop icons:", [(i["label"], i["source"], i["kind"]) for i in icons])


@win_only
def test_explorer_full_layout_round_trip():
    """Arrange the whole real desktop (with three probe files), verify every icon landed,
    nothing overlaps and nothing is off-screen, then restore the original positions."""
    import os
    import time

    from core.layout_engine import apply_layout, desktop_extras, find_overlaps
    from core.scanner import scan_directory
    from integrations.macos_finder import FinderError
    from integrations.windows_desktop import WindowsDesktopBridge

    if os.environ.get("SMARTDESK_WIN_IT_WRITE") != "1":
        pytest.skip("set SMARTDESK_WIN_IT_WRITE=1 to move real desktop icons")
    bridge = WindowsDesktopBridge()
    try:
        original = bridge.read_positions()
    except FinderError as exc:
        pytest.skip(f"No interactive Explorer desktop here: {exc}")
    probes = [bridge.desktop / f"smartdesk-it-{os.getpid()}-{i}.txt" for i in range(3)]
    for p in probes:
        p.write_text("SmartDesk AI integration test")
    try:
        for _ in range(20):
            if all(p.name in bridge.read_positions() for p in probes):
                break
            time.sleep(0.5)
        bridge.set_arrangement("not arranged")
        screen = bridge.screen_info()
        scan = scan_directory(bridge.desktop)
        items = [LayoutItem(i.name, i.kind.value, "Files", None) for i in scan.items]
        items += desktop_extras({i.name for i in items}, bridge.list_icons())
        res = compute_layout(items, screen, "Clean")

        class NoUndo:
            def new_manifest(self, *a, **k):
                return {"id": "it", "kind": "layout", "events": []}

            def log(self, *a, **k):
                pass

            def get(self, *_):
                return None

        out = apply_layout(bridge, res.positions, NoUndo())
        print("layout report:", out, "screen:", screen)
        assert not out["mismatched"], out
        final = bridge.read_positions()
        assert all(screen.on_screen(final[n]) for n in res.positions if n in final)
        cw, ch = screen.cell_size()
        assert not find_overlaps({n: final[n] for n in res.positions if n in final}, cw, ch)
    finally:
        for p in probes:
            p.unlink(missing_ok=True)
        time.sleep(1)
        bridge.set_positions({k: v for k, v in original.items()})
