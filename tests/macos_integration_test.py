"""Reproducible integration test for the real macOS pieces.

These checks need a Mac with a logged-in GUI session, so they are skipped
unless explicitly enabled:

    SMARTDESK_MACOS_IT=1 python -m pytest -s tests/macos_integration_test.py

Read-only checks (default when enabled): screen geometry via PyObjC, Finder
icon positions, Finder arrangement/Stacks detection, atomic no-replace rename
on APFS (in a temporary folder), Keychain round-trip under a test account.

Desktop write check (opt-in, also set SMARTDESK_MACOS_IT_WRITE=1): creates ONE
new file named "SmartDesk-IT-<random>.txt" on the Desktop, moves only that
icon, verifies Finder kept the position, then moves that test file to the
Trash via Finder. No other Desktop item is touched.
"""
from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("SMARTDESK_MACOS_IT") != "1",
    reason="macOS integration tests are opt-in (SMARTDESK_MACOS_IT=1 on a Mac)")


def test_screen_info_from_appkit():
    from integrations.macos_finder import FinderBridge

    info = FinderBridge().screen_info()
    print("\nScreen:", info)
    assert info.width > 0 and info.height > 0
    assert 0 < info.visible_h <= info.height
    assert info.visible_y >= 20, "menu bar should be excluded from the usable area"


def test_read_desktop_positions_and_settings():
    from integrations.macos_finder import FinderBridge

    finder = FinderBridge()
    positions = finder.read_positions()        # triggers the Automation prompt once
    print(f"\nRead {len(positions)} desktop icon positions")
    print("Arrangement:", finder.get_arrangement())
    print("Stacks enabled:", finder.stacks_enabled())
    print("Desktop icons hidden:", finder.desktop_icons_hidden())
    desktop_names = {p.name for p in Path.home().joinpath("Desktop").iterdir()
                     if not p.name.startswith(".")}
    if desktop_names:
        missing = desktop_names - set(positions)
        print("Desktop items Finder did not report:", sorted(missing)[:10])
        assert set(positions) & desktop_names, "Finder positions should name real Desktop items"


def test_atomic_no_replace_rename_on_apfs(tmp_path):
    from core.undo_manager import safe_rename

    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("a")
    b.write_text("b")
    with pytest.raises(OSError):
        safe_rename(a, b)
    assert b.read_text() == "b"
    safe_rename(a, tmp_path / "c.txt")
    assert (tmp_path / "c.txt").read_text() == "a"


def test_keychain_round_trip(monkeypatch):
    from integrations import llm_client

    monkeypatch.setattr(llm_client, "KEYCHAIN_ACCOUNT", f"it-{uuid.uuid4().hex[:6]}")
    llm_client.save_api_key("sk-test-not-real")
    try:
        assert llm_client.load_api_key() == "sk-test-not-real"
    finally:
        llm_client.delete_api_key()
    assert llm_client.load_api_key() is None


@pytest.mark.skipif(os.environ.get("SMARTDESK_MACOS_IT_WRITE") != "1",
                    reason="Desktop write test needs SMARTDESK_MACOS_IT_WRITE=1")
def test_move_one_test_icon_and_verify(tmp_path):
    from core.layout_engine import compare_positions, finder_blockers
    from integrations.macos_finder import FinderBridge, _osascript

    finder = FinderBridge()
    issues = finder_blockers(finder)
    if issues:
        pytest.skip(f"Finder would override positions: {issues}")
    name = f"SmartDesk-IT-{uuid.uuid4().hex[:8]}.txt"
    path = Path.home() / "Desktop" / name
    path.write_text("SmartDesk AI integration test file – safe to delete.")
    try:
        for _ in range(10):
            positions = finder.read_positions()
            if name in positions:
                break
            time.sleep(0.5)
        assert name in positions, "Finder did not report the new icon"
        info = finder.screen_info()
        target = (int(info.visible_x + info.visible_w / 2), int(info.visible_y + info.visible_h / 2))
        report = finder.set_positions({name: target})
        assert name in report["ok"], report
        time.sleep(0.5)
        actual = finder.read_positions()
        print(f"\nRequested {target}, Finder reports {actual.get(name)}")
        assert compare_positions({name: target}, actual, tolerance=60) == []
    finally:
        # Move only our own test file to the Trash (recoverable).
        _osascript('on run argv\ntell application "Finder" to delete (POSIX file (item 1 of argv) as alias)\nend run',
                   [str(path)])
