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
