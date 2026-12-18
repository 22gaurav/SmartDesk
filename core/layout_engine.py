"""Desktop icon layout calculation (pure geometry, no OS calls).

Coordinates are desktop coordinates (Finder points on macOS, list-view pixels on
Windows): origin at the top-left
of the main display, y growing downwards, positions referring to icon centres.
The usable area excludes the menu bar and the Dock (taskbar on Windows) (``ScreenInfo.visible_*``).

Every arranged icon gets its own grid cell, so icons and their labels cannot
overlap. Cells under pinned or unselected icons are reserved first.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

APP_KINDS = {"application", "alias", "shortcut", "system"}


@dataclass
class ScreenInfo:
    width: float = 1470          # MacBook Air M1 default "looks like" resolution
    height: float = 956
    visible_x: float = 0         # usable area (top-left origin)
    visible_y: float = 25        # below the menu bar
    visible_w: float = 1470
    visible_h: float = 856       # minus Dock at the bottom
    screens: int = 1
    dock_position: str = "bottom"
    icon_size: int = 64
    grid_spacing: int = 54
    scale: float = 2.0
    # Set by platforms that report their own grid (Windows): exact cell size and no
    # margin, so arranged icons sit on the system grid.
    cell_w: float = 0
    cell_h: float = 0
    margin: float = 12
    dock_label: str = "Dock"
    menu_bar_label: str = "Menu bar"
    # Work areas (x, y, w, h) of other monitors, in the same coordinates.
    extra_areas: list = field(default_factory=list)

    def areas(self) -> list[tuple[float, float, float, float]]:
        return [(self.visible_x, self.visible_y, self.visible_w, self.visible_h)] + [
            tuple(a) for a in self.extra_areas]

    def on_screen(self, pos: tuple[float, float] | None, slack: float = 4) -> bool:
        """True when an icon centred at ``pos`` is fully inside some visible area."""
        if pos is None:
            return False
        cw, ch = self.cell_size()
        x, y = pos
        for ax, ay, aw, ah in self.areas():
            if (ax - slack <= x - cw / 2 and x + cw / 2 <= ax + aw + slack
                    and ay - slack <= y - self.icon_size / 2 - 6
                    and y - self.icon_size / 2 - 6 + ch <= ay + ah + slack):
                return True
        return False

    def cell_size(self) -> tuple[float, float]:
        """Width/height of one icon cell including its two-line label."""
        if self.cell_w and self.cell_h:
            return float(self.cell_w), float(self.cell_h)
        w = max(80.0, self.icon_size + self.grid_spacing * 0.75)
        h = max(90.0, self.icon_size + self.grid_spacing * 0.75 + 12)
        return w, h


@dataclass
class LayoutItem:
    name: str
    kind: str                    # application/alias/shortcut/system/folder/file/...
    group: str = ""              # semantic group or category label
    position: tuple[float, float] | None = None
    pinned: bool = False
    selected: bool = True        # unselected items keep their position
    label: str = ""              # display name when it differs from the key (Windows)
    source: str = ""             # "", "public" (Public Desktop) or "system" (Recycle Bin…)


@dataclass
class Grid:
    origin_x: float
    origin_y: float
    cell_w: float
    cell_h: float
    cols: int
    rows: int
    icon_size: int

    def center(self, col: int, row: int) -> tuple[float, float]:
        x = self.origin_x + col * self.cell_w + self.cell_w / 2
        y = self.origin_y + row * self.cell_h + self.icon_size / 2 + 6
        return (round(x), round(y))

    def cell_of(self, pos: tuple[float, float]) -> tuple[int, int]:
        col = int((pos[0] - self.origin_x) // self.cell_w)
        row = int((pos[1] - self.origin_y - self.icon_size / 2 - 6 + self.cell_h / 2) // self.cell_h)
        return col, row

    def cells_touched(self, pos: tuple[float, float]) -> set[tuple[int, int]]:
        """All cells an icon (with label) centred at ``pos`` would overlap."""
        out = set()
        half_w, half_h = self.cell_w / 2, self.cell_h / 2
        top = pos[1] - self.icon_size / 2 - 6
        for dx in (-half_w + 1, half_w - 1):
            for dy in (1, self.cell_h - 1):
                c = int((pos[0] + dx - self.origin_x) // self.cell_w)
                r = int((top + dy - self.origin_y) // self.cell_h)
                if 0 <= c < self.cols and 0 <= r < self.rows:
                    out.add((c, r))
        return out


@dataclass
class LayoutResult:
    positions: dict[str, tuple[float, float]]
    overflow: list[str]
    regions: list[tuple[str, tuple[float, float, float, float]]] = field(default_factory=list)
    grid: Grid | None = None
    warnings: list[str] = field(default_factory=list)


def make_grid(screen: ScreenInfo, margin: float | None = None) -> Grid:
    if margin is None:
        margin = screen.margin
    cw, ch = screen.cell_size()
    cols = max(1, int((screen.visible_w - 2 * margin) // cw))
    rows = max(1, int((screen.visible_h - 2 * margin) // ch))
    return Grid(screen.visible_x + margin, screen.visible_y + margin, cw, ch, cols, rows,
                screen.icon_size)


def _section_order(items: list[LayoutItem]) -> list[LayoutItem]:
    # System icons (Recycle Bin, This PC) first, like Windows itself.
    return sorted(items, key=lambda i: (i.kind != "system", i.group.lower(),
                                        (i.label or i.name).lower()))


def _column_major(cols: list[int], rows: int) -> list[tuple[int, int]]:
    return [(c, r) for c in cols for r in range(rows)]


class _Allocator:
    def __init__(self, grid: Grid, reserved: set[tuple[int, int]]) -> None:
        self.grid = grid
        self.used = set(reserved)

    def take(self, candidates: list[tuple[int, int]], items: list[LayoutItem],
             out: dict, overflow: list[str]) -> None:
        free = (c for c in candidates if c not in self.used)
        for item in items:
            cell = next(free, None)
            if cell is None:
                overflow.append(item.name)
                continue
            self.used.add(cell)
            out[item.name] = self.grid.center(*cell)


def compute_layout(items: list[LayoutItem], screen: ScreenInfo, style: str = "Clean"
                   ) -> LayoutResult:
    grid = make_grid(screen)
    reserved: set[tuple[int, int]] = set()
    positions: dict[str, tuple[float, float]] = {}
    warnings: list[str] = []
    offscreen = [it for it in items if it.position is not None and not screen.on_screen(it.position)]
    for it in items:
        # A kept icon that is off-screen is moved anyway: it would be invisible.
        if (it.pinned or not it.selected) and it.position and it not in offscreen:
            reserved |= grid.cells_touched(it.position)
            positions[it.name] = it.position
    movable = [i for i in items if (i.selected and not i.pinned) or i in offscreen]
    if any(not i.selected or i.pinned for i in offscreen):
        warnings.append("Some kept icons were outside the visible screen and are moved back.")
    alloc = _Allocator(grid, reserved)
    overflow: list[str] = []
    regions: list = []
    style = style.capitalize()
    if style == "Category":
        _category(movable, grid, alloc, positions, overflow, regions)
    elif style == "Compact":
        _compact(movable, grid, alloc, positions, overflow)
    elif style == "Balanced":
        _balanced(movable, grid, alloc, positions, overflow, regions)
    else:
        _clean(movable, grid, alloc, positions, overflow)
    if overflow and screen.extra_areas:
        overflow = _place_on_other_monitors(items, overflow, screen, positions)
    # Items without a cell keep their current position (if known).
    for name in overflow:
        src = next((i for i in items if i.name == name), None)
        if src and src.position:
            positions[name] = src.position
    if overflow:
        warnings.append(f"Not enough screen space for {len(overflow)} icon(s); "
                        "they keep their current positions.")
    return LayoutResult(positions, overflow, regions, grid, warnings)


def _place_on_other_monitors(items: list[LayoutItem], overflow: list[str], screen: ScreenInfo,
                             positions: dict[str, tuple[float, float]]) -> list[str]:
    """Put icons that did not fit on the main screen onto the other monitors."""
    cw, ch = screen.cell_size()
    by_name = {i.name: i for i in items}
    left = [by_name[n] for n in overflow if n in by_name]
    for ax, ay, aw, ah in screen.extra_areas:
        if not left:
            break
        m = screen.margin
        g = Grid(ax + m, ay + m, cw, ch, max(1, int((aw - 2 * m) // cw)),
                 max(1, int((ah - 2 * m) // ch)), screen.icon_size)
        reserved = set()
        for it in items:
            if it.name in positions and it.name not in overflow:
                reserved |= g.cells_touched(positions[it.name])
        alloc = _Allocator(g, reserved)
        still: list[str] = []
        alloc.take(_column_major(list(range(g.cols)), g.rows), left, positions, still)
        left = [by_name[n] for n in still]
    return [i.name for i in left]


def desktop_extras(scanned: set[str], icons: list[dict]) -> list[LayoutItem]:
    """Layout items for icons the folder scan cannot see: Public Desktop shortcuts and
    system icons on Windows. They are arranged like everything else (never moved as
    files), so new positions never land on top of them."""
    out = []
    for ic in icons or []:
        key = ic.get("key")
        if not key or key in scanned:
            continue
        kind = ic.get("kind") or "file"
        group = "Applications" if kind in APP_KINDS else ("Folders" if kind == "folder" else "Other")
        pos = ic.get("position")
        out.append(LayoutItem(key, kind, group, tuple(pos) if pos else None, False, True,
                              label=ic.get("label") or key, source=ic.get("source") or ""))
    return out


# ----------------------------------------------------------------------------- styles
def _clean(items, grid, alloc, out, overflow) -> None:
    apps = _section_order([i for i in items if i.kind in APP_KINDS])
    folders = _section_order([i for i in items if i.kind == "folder"])
    files = _section_order([i for i in items if i.kind not in APP_KINDS and i.kind != "folder"])
    alloc.take(_column_major(list(range(grid.cols)), grid.rows), apps, out, overflow)
    alloc.take(_column_major(list(range(grid.cols - 1, -1, -1)), grid.rows), folders, out, overflow)
    # Loose files: bottom rows first (left to right), then cells far from the centre.
    bottom = [(c, r) for r in range(grid.rows - 1, max(-1, grid.rows - 3), -1)
              for c in range(grid.cols)]
    cx, cy = (grid.cols - 1) / 2, (grid.rows - 1) / 2
    rest = sorted(((c, r) for c in range(grid.cols) for r in range(grid.rows)),
                  key=lambda cr: -math.hypot((cr[0] - cx) / max(cx, 1), (cr[1] - cy) / max(cy, 1)))
    alloc.take(bottom + rest, files, out, overflow)


def _compact(items, grid, alloc, out, overflow) -> None:
    order = (_section_order([i for i in items if i.kind in APP_KINDS])
             + _section_order([i for i in items if i.kind == "folder"])
             + _section_order([i for i in items if i.kind not in APP_KINDS and i.kind != "folder"]))
    alloc.take(_column_major(list(range(grid.cols - 1, -1, -1)), grid.rows), order, out, overflow)


def section_label(it: LayoutItem) -> str:
    """Region an item belongs to in the Category and Balanced layouts."""
    if it.kind in APP_KINDS:
        return "Applications"
    if it.kind == "folder" and it.group in ("", "Folders"):
        return "Folders"
    return it.group or "Other"


def _sections(items: list[LayoutItem]) -> list[tuple[str, list[LayoutItem]]]:
    sections: dict[str, list[LayoutItem]] = {}
    for it in items:
        sections.setdefault(section_label(it), []).append(it)
    order = sorted(sections, key=lambda k: (k != "Applications", k == "Other", k != "Folders", k))
    return [(k, _section_order(sections[k])) for k in order]


def _category(items, grid, alloc, out, overflow, regions) -> None:
    sections = _sections(items)
    need = [max(1, math.ceil(len(s) / grid.rows)) for _, s in sections]
    if sum(need) > grid.cols:          # not enough columns: degrade to compact
        _compact(items, grid, alloc, out, overflow)
        return
    col = 0
    for (label, members), width in zip(sections, need):
        cols = list(range(col, col + width))
        alloc.take(_column_major(cols, grid.rows), members, out, overflow)
        x = grid.origin_x + col * grid.cell_w
        regions.append((label, (x, grid.origin_y, width * grid.cell_w, grid.rows * grid.cell_h)))
        col += width


def _balanced(items, grid, alloc, out, overflow, regions) -> None:
    sections = _sections(items)
    if not sections:
        return
    # Smallest number of rows that lets every section fit side by side.
    rows_used = next((r for r in range(1, grid.rows + 1)
                      if sum(math.ceil(len(m) / r) for _, m in sections) <= grid.cols), None)
    if rows_used is None:
        _compact(items, grid, alloc, out, overflow)
        return
    need = [max(1, math.ceil(len(m) / rows_used)) for _, m in sections]
    gap = (grid.cols - sum(need)) / max(1, len(sections))
    top = (grid.rows - rows_used) // 2
    col = gap / 2
    for (label, members), width in zip(sections, need):
        start = int(round(col))
        cols = list(range(start, min(grid.cols, start + width)))
        cells = [(c, r) for c in cols for r in range(top, top + rows_used)]
        alloc.take(cells + _column_major(list(range(grid.cols)), grid.rows), members, out, overflow)
        regions.append((label, (grid.origin_x + start * grid.cell_w,
                                grid.origin_y + top * grid.cell_h,
                                width * grid.cell_w, rows_used * grid.cell_h)))
        col += width + gap


# ----------------------------------------------------------------------------- checks
def find_overlaps(positions: dict[str, tuple[float, float]], cell_w: float, cell_h: float
                  ) -> list[tuple[str, str]]:
    """Pairs of icons whose label boxes would overlap."""
    names = list(positions)
    pairs = []
    for i, a in enumerate(names):
        ax, ay = positions[a]
        for b in names[i + 1:]:
            bx, by = positions[b]
            if abs(ax - bx) < cell_w - 1 and abs(ay - by) < cell_h - 1:
                pairs.append((a, b))
    return pairs


def compare_positions(expected: dict[str, tuple[float, float]],
                      actual: dict[str, tuple[float, float]], tolerance: float = 12
                      ) -> list[str]:
    """Names whose actual Finder position differs from the requested one."""
    bad = []
    for name, (x, y) in expected.items():
        got = actual.get(name)
        if got is None or abs(got[0] - x) > tolerance or abs(got[1] - y) > tolerance:
            bad.append(name)
    return bad


# ----------------------------------------------------------------------------- apply
def finder_blockers(finder) -> list[str]:
    """Finder settings that would override manual icon placement."""
    issues = []
    try:
        arrangement = finder.get_arrangement()
        if arrangement.lower().startswith("arranged"):
            issues.append(f"arrangement:{arrangement}")
    except Exception as exc:
        issues.append(f"error:{exc}")
    try:
        if finder.stacks_enabled():
            issues.append("stacks")
    except Exception:
        pass
    return issues


def apply_layout(finder, positions: dict[str, tuple[float, float]], undo,
                 manifest_id: str | None = None, target: str = "Desktop",
                 wait_for_new: int = 0) -> dict:
    """Move real desktop icons, recording original positions first, then verify.

    ``wait_for_new`` retries reading positions (0.7 s apart) while some icons –
    e.g. folders created a moment ago – are not yet visible to Finder.
    Returns {"manifest_id", "applied", "mismatched", "errors"}.
    """
    import time

    original = finder.read_positions()
    for _ in range(wait_for_new):
        if all(n in original for n in positions):
            break
        time.sleep(0.7)
        original = finder.read_positions()
    wanted = {n: p for n, p in positions.items() if n in original}
    missing = [n for n in positions if n not in original]
    icons = {"original": {k: list(v) for k, v in original.items()},
             "proposed": {k: list(v) for k, v in wanted.items()}, "status": "pending"}
    manifest = undo.get(manifest_id) if manifest_id else None
    if manifest is None:
        manifest = undo.new_manifest("layout", target, icons=icons,
                                     summary=f"Rearranged {len(wanted)} desktop icons")
    else:
        manifest["icons"] = icons
        undo.save(manifest)
    report = finder.set_positions(wanted)
    actual = finder.read_positions()
    mismatched = compare_positions(wanted, actual)
    icons["actual"] = {k: list(v) for k, v in actual.items() if k in wanted}
    icons["status"] = "applied" if not mismatched else "partial"
    if manifest["kind"] == "layout":
        manifest["status"] = "completed"
    undo.log(manifest, f"Icons: {len(wanted) - len(mismatched)} placed, "
                       f"{len(mismatched)} not where requested")
    errors = dict(report.get("errors", {}))
    for n in missing:
        errors[n] = "Not found on the desktop"
    return {"manifest_id": manifest["id"], "applied": len(wanted) - len(mismatched),
            "mismatched": mismatched, "errors": errors}
