"""Read-only directory scanning.

The scanner only uses ``os.scandir``/``lstat`` metadata. It never follows
symbolic links, never opens file contents and never writes to the target.
"""
from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

# macOS "dataless" flag: file content lives only in iCloud.
SF_DATALESS = 0x40000000
ALIAS_MAGIC = b"book\x00\x00\x00\x00mark\x00\x00\x00\x00"

BUNDLE_SUFFIXES = {".app", ".bundle", ".framework", ".plugin", ".kext", ".prefPane",
                   ".xcodeproj", ".xcworkspace", ".photoslibrary", ".pkg", ".mpkg",
                   ".rtfd", ".pages", ".numbers", ".key", ".band", ".logicx", ".fcpbundle"}
SHORTCUT_SUFFIXES = {".webloc", ".inetloc", ".fileloc", ".url", ".desktop", ".lnk"}
PROJECT_MARKERS = {".git", ".hg", ".svn", "pyvenv.cfg", "package.json", "pyproject.toml",
                   "setup.py", "Cargo.toml", "go.mod", "pom.xml", "build.gradle",
                   "CMakeLists.txt", "Makefile", "Gemfile", "Package.swift", "node_modules",
                   ".venv", "venv", "requirements.txt", ".idea", ".vscode", "composer.json"}
SKIP_DIR_NAMES = {"node_modules", "__pycache__", ".venv", "venv", "env", ".git",
                  "site-packages", "build", "dist", ".tox", ".mypy_cache"}


class ItemKind(str, Enum):
    FILE = "file"
    FOLDER = "folder"
    APPLICATION = "application"
    ALIAS = "alias"            # Finder alias or symbolic link
    SHORTCUT = "shortcut"      # .webloc, .inetloc and similar
    BUNDLE = "bundle"          # other package directories (.pages, .rtfd, ...)


CATEGORY_BY_EXT: dict[str, str] = {}
for _cat, _exts in {
    "pdf": ["pdf"],
    "document": ["doc", "docx", "rtf", "odt", "pages", "rtfd", "tex", "epub"],
    "text": ["txt", "md", "markdown", "rst", "log", "org"],
    "spreadsheet": ["csv", "tsv", "xls", "xlsx", "ods", "numbers"],
    "presentation": ["ppt", "pptx", "key", "odp"],
    "code": ["py", "ipynb", "java", "c", "h", "cpp", "cc", "hpp", "cs", "js", "jsx", "ts",
             "tsx", "go", "rs", "rb", "php", "swift", "kt", "m", "mm", "scala", "r", "jl",
             "sh", "zsh", "bash", "sql", "html", "css", "scss", "json", "yaml", "yml",
             "toml", "xml", "lua", "dart", "pl", "ini", "cfg"],
    "image": ["png", "jpg", "jpeg", "heic", "heif", "gif", "bmp", "tiff", "tif", "webp",
              "svg", "raw", "cr2", "nef", "dng", "psd", "ai", "sketch", "fig"],
    "video": ["mp4", "mov", "m4v", "avi", "mkv", "webm", "wmv", "flv"],
    "audio": ["mp3", "m4a", "wav", "aac", "flac", "ogg", "aiff", "aif", "opus"],
    "archive": ["zip", "tar", "gz", "tgz", "bz2", "xz", "7z", "rar", "iso"],
    # Installers and programs: grouped as applications, never opened or run.
    "executable": ["exe", "msi", "msix", "appx", "apk", "aab", "ipa", "jar", "appimage",
                   "deb", "rpm", "dmg", "pkg", "bat", "cmd", "ps1", "command"],
}.items():
    for _e in _exts:
        CATEGORY_BY_EXT[_e] = _cat

TYPE_LABELS = {
    "pdf": "PDF document", "document": "Word processing document", "text": "Plain text note",
    "spreadsheet": "Spreadsheet", "presentation": "Presentation slides",
    "code": "Source code", "executable": "Application or installer", "image": "Image", "screenshot": "Screenshot image",
    "video": "Video", "audio": "Audio recording", "archive": "Compressed archive",
    "folder": "Folder", "application": "Application", "alias": "Alias shortcut",
    "shortcut": "Internet shortcut", "other": "File",
}

SCREENSHOT_RE = re.compile(
    r"^(screen ?shot|screenshot|cleanshot|capture d.écran|bildschirmfoto|schermata|"
    r"captura de pantalla|スクリーンショット|snip|screen recording)", re.IGNORECASE)


@dataclass
class ScanItem:
    """One entry found by the scanner."""

    path: Path
    name: str
    kind: ItemKind
    category: str
    size: int
    mtime: float
    inode: int
    is_protected: bool = False        # git repo, project, venv, bundle ...
    in_icloud_only: bool = False
    sample_children: list[str] = field(default_factory=list)
    relative: str = ""                # path relative to scan root

    @property
    def ext(self) -> str:
        return self.path.suffix.lower().lstrip(".")

    @property
    def is_movable_file(self) -> bool:
        """Only ordinary, locally available files are candidates for grouping."""
        return self.kind == ItemKind.FILE and not self.in_icloud_only

    @property
    def type_label(self) -> str:
        return TYPE_LABELS.get(self.category, "File")


@dataclass
class ScanResult:
    root: Path
    items: list[ScanItem]
    skipped: list[tuple[str, str]] = field(default_factory=list)   # (path, reason)
    errors: list[tuple[str, str]] = field(default_factory=list)

    def files(self) -> list[ScanItem]:
        return [i for i in self.items if i.is_movable_file]

    def folders(self) -> list[ScanItem]:
        return [i for i in self.items if i.kind == ItemKind.FOLDER]

    def by_kind(self, *kinds: ItemKind) -> list[ScanItem]:
        return [i for i in self.items if i.kind in kinds]


class ScanCancelled(Exception):
    pass


def classify_file(name: str) -> str:
    ext = Path(name).suffix.lower().lstrip(".")
    category = CATEGORY_BY_EXT.get(ext, "other")
    if category == "image" and SCREENSHOT_RE.match(name):
        return "screenshot"
    if category == "video" and SCREENSHOT_RE.match(name):
        return "video"
    return category


def is_finder_alias(path: Path) -> bool:
    """Detect Finder alias files by their bookmark header (read 16 bytes only)."""
    try:
        with open(path, "rb") as fh:
            return fh.read(16) == ALIAS_MAGIC
    except OSError:
        return False


def is_hidden(name: str, st: os.stat_result | None = None) -> bool:
    if name.startswith(".") or name in {"Icon\r", "$RECYCLE.BIN", "desktop.ini"}:
        return True
    if name.lower() in {"thumbs.db", "desktop.ini", "system volume information"}:
        return True
    flags = getattr(st, "st_flags", 0) if st else 0
    if flags & getattr(stat, "UF_HIDDEN", 0x8000):
        return True
    # Windows: hidden or system attribute (FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM).
    attrs = getattr(st, "st_file_attributes", 0) if st else 0
    return bool(attrs & 0x6)


def is_protected_dir(path: Path) -> bool:
    """True for directories whose internal structure must never be changed."""
    if path.suffix in BUNDLE_SUFFIXES:
        return True
    try:
        names = set(os.listdir(path))
    except OSError:
        return True
    return bool(names & PROJECT_MARKERS)


def sample_children(path: Path, limit: int = 12) -> list[str]:
    """Return a few visible immediate child names (no recursion)."""
    out: list[str] = []
    try:
        with os.scandir(path) as it:
            for entry in it:
                if not is_hidden(entry.name):
                    out.append(entry.name)
                    if len(out) >= limit:
                        break
    except OSError:
        pass
    return out


def _make_item(entry: os.DirEntry, root: Path, sample_folders: bool) -> ScanItem | None:
    st = entry.stat(follow_symlinks=False)
    path = Path(entry.path)
    rel = os.path.relpath(entry.path, root)
    common = dict(path=path, name=entry.name, size=st.st_size, mtime=st.st_mtime,
                  # DirEntry.stat() leaves st_ino at 0 on Windows; inode() fetches the real one.
                  inode=st.st_ino or entry.inode(), relative=rel)
    if entry.is_symlink():
        return ScanItem(kind=ItemKind.ALIAS, category="alias", is_protected=True, **common)
    if entry.is_dir(follow_symlinks=False):
        suffix = path.suffix
        if suffix == ".app":
            return ScanItem(kind=ItemKind.APPLICATION, category="application",
                            is_protected=True, **common)
        if suffix in BUNDLE_SUFFIXES:
            cat = classify_file(entry.name)
            return ScanItem(kind=ItemKind.BUNDLE, category=cat if cat != "other" else "document",
                            is_protected=True, **common)
        item = ScanItem(kind=ItemKind.FOLDER, category="folder",
                        is_protected=is_protected_dir(path), **common)
        if sample_folders:
            item.sample_children = sample_children(path)
        return item
    if not entry.is_file(follow_symlinks=False):
        return None
    if path.suffix.lower() in SHORTCUT_SUFFIXES:
        return ScanItem(kind=ItemKind.SHORTCUT, category="shortcut", is_protected=True, **common)
    if st.st_size < 4096 and path.suffix == "" and is_finder_alias(path):
        return ScanItem(kind=ItemKind.ALIAS, category="alias", is_protected=True, **common)
    dataless = bool(getattr(st, "st_flags", 0) & SF_DATALESS)
    return ScanItem(kind=ItemKind.FILE, category=classify_file(entry.name),
                    in_icloud_only=dataless, **common)


def scan_directory(
    root: Path,
    recursive: bool = False,
    sample_folders: bool = True,
    max_items: int = 20000,
    cancel: Callable[[], bool] | None = None,
) -> ScanResult:
    """Scan ``root`` (optionally recursively) without following symlinks.

    Recursive mode descends only into ordinary folders; projects, repositories,
    virtual environments and bundles are listed but never entered.
    """
    root = Path(root)
    result = ScanResult(root=root, items=[])
    if not root.is_dir():
        result.errors.append((str(root), "Not a directory"))
        return result
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(os.scandir(current), key=lambda e: e.name.lower())
        except PermissionError as exc:
            result.errors.append((str(current), f"Permission denied: {exc.strerror}"))
            continue
        except OSError as exc:
            result.errors.append((str(current), str(exc)))
            continue
        for entry in entries:
            if cancel and cancel():
                raise ScanCancelled()
            try:
                st = entry.stat(follow_symlinks=False)
                if is_hidden(entry.name, st):
                    result.skipped.append((entry.path, "hidden or system item"))
                    continue
                item = _make_item(entry, root, sample_folders and current == root)
            except OSError as exc:
                result.errors.append((entry.path, str(exc)))
                continue
            if item is None:
                result.skipped.append((entry.path, "special file"))
                continue
            if item.in_icloud_only:
                result.skipped.append((entry.path, "iCloud file not downloaded"))
            result.items.append(item)
            if (recursive and item.kind == ItemKind.FOLDER and not item.is_protected
                    and entry.name not in SKIP_DIR_NAMES):
                stack.append(item.path)
            if len(result.items) >= max_items:
                result.errors.append((str(root), f"Stopped after {max_items} items"))
                return result
    return result
