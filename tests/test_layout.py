"""Layout geometry, overlap prevention and the (mocked) Finder bridge."""
import os

import pytest

from core.layout_engine import (LayoutItem, ScreenInfo, apply_layout, compare_positions,
                                compute_layout, find_overlaps, finder_blockers, make_grid)
from integrations.macos_finder import FinderPermissionError, MockFinder

STYLES = ["Clean", "Category", "Compact", "Balanced"]


def items(n_apps=3, n_folders=4, n_files=12):
    out = [LayoutItem(f"App{i}.app", "application") for i in range(n_apps)]
    out += [LayoutItem(f"Folder {i}", "folder") for i in range(n_folders)]
    out += [LayoutItem(f"file{i}.pdf", "file", group=("Research" if i % 2 else "Work"))
            for i in range(n_files)]
    return out


def inside(screen, pos):
    x, y = pos
    return (screen.visible_x <= x <= screen.visible_x + screen.visible_w and
            screen.visible_y <= y <= screen.visible_y + screen.visible_h)


@pytest.mark.parametrize("style", STYLES)
def test_no_overlaps_and_inside_visible_area(style):
    screen = ScreenInfo()
    res = compute_layout(items(), screen, style)
    cw, ch = screen.cell_size()
    assert not res.overflow
    assert not find_overlaps(res.positions, cw, ch)
    assert all(inside(screen, p) for p in res.positions.values())


@pytest.mark.parametrize("w,h", [(1280, 800), (1470, 956), (2560, 1440), (3024, 1964)])
def test_adapts_to_resolutions(w, h):
    screen = ScreenInfo(width=w, height=h, visible_w=w, visible_h=h - 100)
    res = compute_layout(items(5, 10, 40), screen, "Clean")
    cw, ch = screen.cell_size()
    assert not find_overlaps(res.positions, cw, ch)
    assert make_grid(screen).cols == int((w - 24) // cw)


def test_clean_layout_sides():
    screen = ScreenInfo()
    res = compute_layout(items(), screen, "Clean")
    mid = screen.visible_x + screen.visible_w / 2
    assert all(res.positions[f"App{i}.app"][0] < mid for i in range(3))
    assert all(res.positions[f"Folder {i}"][0] > mid for i in range(4))
    grid = res.grid
    bottom_y = grid.center(0, grid.rows - 1)[1]
    assert res.positions["file0.pdf"][1] == bottom_y


def test_avoids_dock_and_menu_bar():
    screen = ScreenInfo(visible_y=25, visible_h=956 - 25 - 90)
    res = compute_layout(items(5, 10, 80), screen, "Compact")
    icon = screen.icon_size
    for x, y in res.positions.values():
        assert y - icon / 2 >= 25
        assert y + icon / 2 <= 25 + screen.visible_h


def test_pinned_and_unselected_items_keep_positions_and_are_avoided():
    screen = ScreenInfo()
    grid = make_grid(screen)
    pin_pos = grid.center(0, 0)
    keep_pos = grid.center(grid.cols - 1, 0)
    its = items()
    its.append(LayoutItem("Pinned.pdf", "file", position=pin_pos, pinned=True))
    its.append(LayoutItem("Untouched.txt", "file", position=keep_pos, selected=False))
    res = compute_layout(its, screen, "Clean")
    assert res.positions["Pinned.pdf"] == pin_pos
    assert res.positions["Untouched.txt"] == keep_pos
    cw, ch = screen.cell_size()
    assert not find_overlaps(res.positions, cw, ch)


def test_insufficient_space_reported():
    screen = ScreenInfo(visible_w=300, visible_h=300)
    its = items(2, 2, 30)
    for i, it in enumerate(its):
        it.position = (10 + i, 10 + i)
    res = compute_layout(its, screen, "Clean")
    assert res.overflow and res.warnings
    for name in res.overflow:                 # overflowed items keep their position
        assert res.positions[name] == next(i.position for i in its if i.name == name)


def test_category_regions_do_not_overlap():
    res = compute_layout(items(), ScreenInfo(), "Category")
    labels = [r[0] for r in res.regions]
    assert labels[0] == "Applications" and "Research" in labels and "Work" in labels
    rects = [r[1] for r in res.regions]
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            assert a[0] + a[2] <= b[0] + 0.01 or b[0] + b[2] <= a[0] + 0.01


def test_compare_positions():
    assert compare_positions({"a": (10, 10)}, {"a": (15, 12)}) == []
    assert compare_positions({"a": (10, 10)}, {"a": (100, 12)}) == ["a"]
    assert compare_positions({"a": (10, 10)}, {}) == ["a"]


# ----------------------------------------------------------------------------- mock Finder
def desktop(tmp_path, n=5):
    for i in range(n):
        (tmp_path / f"f{i}.txt").write_text("x")
    return tmp_path


def test_apply_layout_with_mock_finder(tmp_path, undo):
    finder = MockFinder(desktop(tmp_path))
    screen = finder.screen_info()
    its = [LayoutItem(n, "file", position=p) for n, p in finder.read_positions().items()]
    res = compute_layout(its, screen, "Compact")
    rep = apply_layout(finder, res.positions, undo)
    assert rep["applied"] == 5 and not rep["mismatched"]
    m = undo.get(rep["manifest_id"])
    assert m["icons"]["original"] and m["icons"]["proposed"] and m["status"] == "completed"


def test_finder_override_detected(tmp_path, undo):
    finder = MockFinder(desktop(tmp_path), override={"f0.txt": (5, 5)})
    rep = apply_layout(finder, {"f0.txt": (500, 500), "f1.txt": (700, 500)}, undo)
    assert rep["mismatched"] == ["f0.txt"]


def test_auto_arrangement_and_stacks_detected(tmp_path, undo):
    finder = MockFinder(desktop(tmp_path), arrangement="arranged by name", stacks=True)
    issues = finder_blockers(finder)
    assert "stacks" in issues and any(i.startswith("arrangement") for i in issues)
    rep = apply_layout(finder, {"f0.txt": (500, 500)}, undo)
    assert rep["mismatched"] == ["f0.txt"]         # Finder ignored the request


def test_finder_permission_denied(tmp_path, undo):
    finder = MockFinder(desktop(tmp_path), deny=True)
    with pytest.raises(FinderPermissionError) as exc:
        apply_layout(finder, {"f0.txt": (1, 1)}, undo)
    assert "Automation" in str(exc.value)


def test_missing_items_reported(tmp_path, undo):
    finder = MockFinder(desktop(tmp_path))
    rep = apply_layout(finder, {"ghost.txt": (1, 1)}, undo)
    assert "ghost.txt" in rep["errors"]


def test_scanner_permission_error_reported(tmp_path, monkeypatch):
    from core import scanner

    def deny(path):
        raise PermissionError(13, "Operation not permitted")

    monkeypatch.setattr(scanner.os, "scandir", deny)
    res = scanner.scan_directory(tmp_path)
    assert res.errors and "Permission denied" in res.errors[0][1]
