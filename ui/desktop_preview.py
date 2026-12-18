"""Scaled, interactive preview of the desktop icon layout.

Shows the screen, menu bar, Dock/taskbar region, layout regions and every icon at its
current or proposed position. In "Proposed" mode icons can be dragged (they
snap to free grid cells) and pinned with a right-click.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QGraphicsItem, QGraphicsRectItem, QGraphicsScene,
                               QGraphicsSimpleTextItem, QGraphicsView, QMenu)

from core.layout_engine import Grid, LayoutItem, ScreenInfo, section_label

KIND_COLORS = {
    "application": "#5E81F4", "alias": "#7C8CF8", "shortcut": "#7C8CF8",
    "folder": "#4FA3E0", "new_folder": "#34C759", "file": "#A0A4AE",
}
REGION_COLORS = ["#5E81F4", "#34C759", "#FF9F0A", "#AF52DE", "#FF375F", "#64D2FF", "#FFD60A"]


class IconItem(QGraphicsRectItem):
    def __init__(self, view: "DesktopPreview", item: LayoutItem, size: float, color: str):
        super().__init__(-size / 2, -size / 2, size, size)
        self.view = view
        self.layout_item = item
        self.setBrush(QBrush(QColor(color)))
        self.setPen(QPen(QColor(0, 0, 0, 60), 1))
        self.setToolTip(f"{item.label or item.name}\n{item.group or item.kind}"
                        + ("\n(Public Desktop)" if item.source == "public" else ""))
        label = QGraphicsSimpleTextItem(_elide(item.label or item.name, 14), self)
        font = QFont()
        font.setPointSizeF(max(7.0, size * 0.17))
        label.setFont(font)
        label.setBrush(QBrush(view.palette().text().color()))
        br = label.boundingRect()
        label.setPos(-br.width() / 2, size / 2 + 2)
        self.pin = QGraphicsSimpleTextItem("📌", self)
        self.pin.setPos(size / 2 - 10, -size / 2 - 6)
        self.pin.setVisible(item.pinned)
        self.setAcceptHoverEvents(True)
        self._drag_start: QPointF | None = None

    def set_editable(self, editable: bool) -> None:
        self.setFlag(QGraphicsItem.ItemIsMovable, editable and not self.layout_item.pinned)
        self.setCursor(Qt.OpenHandCursor if editable else Qt.ArrowCursor)

    def mousePressEvent(self, event):
        self._drag_start = self.pos()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self._drag_start is not None and self.pos() != self._drag_start:
            self.view.icon_dropped(self, self._drag_start)
        self._drag_start = None

    def contextMenuEvent(self, event):
        menu = QMenu()
        action = menu.addAction("Unpin Icon" if self.layout_item.pinned else "Pin Icon (keep position)")
        if menu.exec(event.screenPos()) == action:
            self.view.toggle_pin(self.layout_item.name)


def _elide(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


class DesktopPreview(QGraphicsView):
    """Emits ``positionsEdited`` after a drag and ``pinToggled(name)`` on pin changes."""

    positionsEdited = Signal(dict)
    pinToggled = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        self.setMinimumHeight(260)
        self.screen = ScreenInfo()
        self.grid: Grid | None = None
        self.items_by_name: dict[str, LayoutItem] = {}
        self.current: dict[str, tuple[float, float]] = {}
        self.proposed: dict[str, tuple[float, float]] = {}
        self.regions: list = []
        self.new_folders: set[str] = set()
        self.mode = "proposed"
        self.message = ""
        self._icons: dict[str, IconItem] = {}

    # ------------------------------------------------------------------ data
    def set_data(self, screen: ScreenInfo, items: list[LayoutItem],
                 current: dict, proposed: dict, regions=None, grid: Grid | None = None,
                 new_folders: set[str] | None = None) -> None:
        self.screen = screen
        self.items_by_name = {i.name: i for i in items}
        self.current, self.proposed = dict(current), dict(proposed)
        self.regions = regions or []
        self.grid = grid
        self.new_folders = new_folders or set()
        self.message = ""
        self.redraw()

    def show_message(self, text: str) -> None:
        self.message = text
        self.redraw()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.redraw()

    # ------------------------------------------------------------------ drawing
    def redraw(self) -> None:
        scene = self.scene()
        scene.clear()
        self._icons.clear()
        s = self.screen
        pal = self.palette()
        scene.setSceneRect(QRectF(0, 0, s.width, s.height))
        bg = QGraphicsRectItem(0, 0, s.width, s.height)
        bg.setBrush(QBrush(QColor("#2B3A55") if pal.window().color().lightness() < 128
                           else QColor("#DCE6F5")))
        bg.setPen(QPen(pal.mid().color(), 2))
        scene.addItem(bg)
        menubar = scene.addRect(0, 0, s.width, max(0.0, s.visible_y), QPen(Qt.NoPen),
                                QBrush(QColor(0, 0, 0, 70)))
        menubar.setToolTip(s.menu_bar_label)
        self._draw_dock()
        if self.message:
            t = scene.addSimpleText(self.message)
            f = QFont()
            f.setPointSize(22)
            t.setFont(f)
            t.setBrush(QBrush(pal.text().color()))
            t.setPos(40, s.height / 2 - 20)
        if self.mode == "proposed":
            for idx, (label, (x, y, w, h)) in enumerate(self.regions):
                color = QColor(REGION_COLORS[idx % len(REGION_COLORS)])
                color.setAlpha(50)
                r = scene.addRect(x, y, w, h, QPen(color.darker(120), 1, Qt.DashLine), QBrush(color))
                r.setZValue(-1)
                txt = scene.addSimpleText(_elide(label, max(4, int(w / 11))))
                f = QFont()
                f.setPointSizeF(14)
                f.setBold(True)
                txt.setFont(f)
                txt.setBrush(QBrush(QColor(REGION_COLORS[idx % len(REGION_COLORS)]).darker(150)))
                txt.setPos(x + 4, y + 2)
                txt.setToolTip(label)
        positions = self.proposed if self.mode == "proposed" else self.current
        icon = max(28.0, float(s.icon_size) * 0.8)
        region_index = {label: i for i, (label, _) in enumerate(self.regions)}
        for name, pos in positions.items():
            item = self.items_by_name.get(name) or LayoutItem(name, "file")
            kind = "new_folder" if name in self.new_folders else item.kind
            color = KIND_COLORS.get(kind, KIND_COLORS["file"])
            if kind == "file" and self.mode == "proposed" and section_label(item) in region_index:
                color = REGION_COLORS[region_index[section_label(item)] % len(REGION_COLORS)]
            gi = IconItem(self, item, icon, color)
            gi.setPos(QPointF(*pos))
            gi.set_editable(self.mode == "proposed")
            scene.addItem(gi)
            self._icons[name] = gi
        self.fit()

    def _draw_dock(self) -> None:
        s = self.screen
        brush = QBrush(QColor(255, 255, 255, 60))
        pen = QPen(Qt.NoPen)
        bottom = s.visible_y + s.visible_h
        full = s.dock_label != "Dock"          # the Windows taskbar spans the whole edge
        rect = None
        if s.dock_position == "left" and s.visible_x > 0:
            rect = self.scene().addRect(0, s.visible_y, s.visible_x, s.visible_h, pen, brush)
        elif s.dock_position == "right" and s.visible_x + s.visible_w < s.width:
            rect = self.scene().addRect(s.visible_x + s.visible_w, s.visible_y,
                                        s.width - s.visible_x - s.visible_w, s.visible_h, pen, brush)
        elif s.dock_position == "top" and s.visible_y > 0:
            rect = self.scene().addRect(0, 0, s.width, s.visible_y, pen, brush)
        elif bottom < s.height:
            x, w = (0, s.width) if full else (s.width * 0.2, s.width * 0.6)
            rect = self.scene().addRect(x, bottom, w, s.height - bottom, pen, brush)
        if rect is not None:
            rect.setToolTip(s.dock_label)

    def fit(self) -> None:
        self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    # ------------------------------------------------------------------ editing
    def icon_dropped(self, icon: IconItem, start: QPointF) -> None:
        """Snap a dragged icon to the nearest free grid cell or put it back."""
        name = icon.layout_item.name
        if self.grid is None:
            icon.setPos(start)
            return
        g = self.grid
        col, row = g.cell_of((icon.pos().x(), icon.pos().y()))
        col, row = min(max(col, 0), g.cols - 1), min(max(row, 0), g.rows - 1)
        target = g.center(col, row)
        for other, pos in self.proposed.items():
            if other != name and abs(pos[0] - target[0]) < g.cell_w - 1 and \
                    abs(pos[1] - target[1]) < g.cell_h - 1:
                icon.setPos(start)            # occupied: refuse overlap
                return
        icon.setPos(QPointF(*target))
        self.proposed[name] = target
        self.positionsEdited.emit(dict(self.proposed))

    def toggle_pin(self, name: str) -> None:
        self.pinToggled.emit(name)
