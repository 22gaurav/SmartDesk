# SmartDesk AI

An intelligent desktop and folder organizer for macOS (Apple Silicon and Intel) and Windows 10/11 (x64). Free and open source (MIT).

SmartDesk AI looks at your loose files: their names, a little of their content, and their metadata. It groups related files using local semantic embeddings and suggests meaningful folder names. It can also tidy your real desktop icons (Finder on macOS, File Explorer on Windows) into a clean layout. Every change is previewed first, nothing happens until you approve it, and everything can be undone.

* **Organize Desktop** (Mode A): groups loose desktop files into new folders, then lays out the remaining icons.
* **Organize Folder** (Mode B): does the same inside any folder you pick. Subfolders are optional and off by default.
* **Rearrange Desktop** (Mode C): moves icons only. No files are touched.

Everything runs locally. An LLM is optional: you can use Ollama on your computer, or OpenAI with an explicit preview before anything is sent.

## Download (free)

Get the latest version from **[Releases](https://github.com/22gaurav/SmartDesk/releases/latest)**: `SmartDeskAI-macOS-AppleSilicon.zip`, `SmartDeskAI-macOS-Intel.zip` or `SmartDeskAI-windows-x64.zip`. The release page has the first-launch steps (macOS **Privacy & Security → Open Anyway**, Windows **More info → Run anyway**) and the permissions to allow. They're also in [RELEASE_NOTES.md](RELEASE_NOTES.md).

Maintainers: to publish a new version, set `VERSION` (for example `1.0.1`) and push `main` to the `release` branch (`git push origin main:release`), or push a tag such as `v1.0.1`. GitHub Actions builds and tests all three versions, then publishes the release with the notes from `RELEASE_NOTES.md`.

---

## Quick start (run from source)

```bash
# macOS 12+, Apple Silicon. Python 3.11 is recommended (brew install python@3.11)
cd SmartDeskAI
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py --demo      # safe demo: generated sample desktop + simulated Finder
python main.py             # your real Desktop
```

The first Smart Scan downloads `all-MiniLM-L6-v2` (about 90 MB) into `~/Library/Caches/SmartDeskAI/models`. After that, the app works fully offline.

## Build the .app

```bash
bash build.sh                      # venv, dependencies, tests, model download, PyInstaller, ad-hoc signing
cp -R "dist/SmartDesk AI.app" /Applications/
```

Options: `SKIP_TESTS=1 bash build.sh`, `PREFETCH_MODEL=0 bash build.sh`, `PYTHON=/path/to/python3.11 bash build.sh`.

The app is signed ad hoc, not notarized. On the first launch, right-click the app and choose **Open**.

## Windows

Run from source (64-bit Python 3.11 from python.org):

```powershell
cd SmartDeskAI
py -3.11 -m venv .venv; .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # smaller CPU-only build
pip install -r requirements.txt
python main.py --demo
python main.py
```

Build the app on Windows with `.\build.ps1` (same options as `build.sh` via `$env:SKIP_TESTS`, `$env:PREFETCH_MODEL`, `$env:PYTHON`). It produces `dist\SmartDesk AI\SmartDesk AI.exe` and `dist\SmartDeskAI-windows-x64.zip`. PyInstaller cannot cross-compile, so the `.exe` must be built on Windows. The GitHub Actions workflow (`.github/workflows/build.yml`) does this on `windows-latest`: it runs the tests (including real Explorer, Credential Manager and rename checks), builds, self-tests the packaged app, and uploads the zip as a build artifact. Pushing a `v*` tag also attaches the zip to a release.

The `.exe` is not code-signed, so SmartScreen may show "Windows protected your PC" on first launch: choose **More info → Run anyway**.

How the macOS pieces map to Windows:

| macOS | Windows |
|---|---|
| Finder `desktop position` via AppleScript | Explorer's desktop `IFolderView` (`GetItemPosition` / `SelectAndPositionItems`) via `comtypes` |
| Sort By → None | View → Auto arrange icons is turned off (with your approval, recorded in History) |
| Desktop Stacks | not applicable |
| `NSScreen` visible frame, Dock | primary monitor work area, taskbar edge, per-monitor DPI |
| Keychain | Windows Credential Manager (`keyring`) |
| `renamex_np(RENAME_EXCL)` | `MoveFileExW` without `MOVEFILE_REPLACE_EXISTING` (fails instead of overwriting, never copies) |
| `~/Library/...` | `%APPDATA%\SmartDeskAI`, `%LOCALAPPDATA%\SmartDeskAI\Cache` and `\Logs` |
| Privacy & Security prompts | none needed; if Defender's *Controlled folder access* is on, allow SmartDesk AI there |

The Desktop folder is found with `SHGetKnownFolderPath`, so a OneDrive-redirected Desktop works. Icons from the Public Desktop are shown and can be arranged, but only files in your own Desktop folder are ever moved. Hidden/system files (`desktop.ini`, `Thumbs.db`) and Windows reserved names (`CON`, `COM1`, …) are skipped.

## Tests

```bash
python -m pytest -q tests                      # 82 tests: temp folders + mock Finder, never the real Desktop
python benchmark.py                            # timings for 50 / 200 / 1000 generated files
SMARTDESK_MACOS_IT=1 python -m pytest -s tests/macos_integration_test.py          # real Finder, read-only
SMARTDESK_MACOS_IT=1 SMARTDESK_MACOS_IT_WRITE=1 python -m pytest -s tests/macos_integration_test.py
```

The write variant creates **one** file named `SmartDesk-IT-xxxx.txt` on the Desktop, moves only that icon, checks the result, and then sends that file to the Trash.

---

## How it works

```
scan (metadata only) → limited extraction → MiniLM embeddings (cached in SQLite)
   → FAISS / NumPy top-K neighbours → similarity graph → anti-chaining split
   → prune / merge / reject weak groups → keyword summary → folder names
   → editable preview → confirmation → manifest → safe moves → icon layout → verify
```

| Step | Details |
|---|---|
| Scanning | `os.scandir` + `lstat`. Symlinks are never followed. Hidden and system files are skipped. Projects, Git repos, venvs and bundles are never entered. iCloud-only files (dataless) are skipped instead of downloaded. |
| Extraction | PDF: first 3 pages (PyMuPDF). DOCX: first paragraphs. PPTX: first 6 slides. XLSX/CSV: first rows. Text and code: first 2,000 characters, favouring comments, docstrings and identifiers. Images: EXIF via Pillow (HEIC via pillow-heif). Archives: member names. Audio/video: Spotlight metadata (`mdls`). Any failure falls back to the filename. No OCR, captioning or transcription. |
| Embeddings | `all-MiniLM-L6-v2`, 384-d, normalised, batched, on the MPS GPU when available. Cached by path + mtime + size + model version, so unchanged files are never re-embedded. The model loads lazily and then stays in memory. |
| Neighbours | `faiss.IndexFlatIP` above 300 files; a direct NumPy cosine matrix below that. FAISS only proposes candidate neighbours. |
| Clustering | Mutual top-K edges ≥ threshold → connected components → average-linkage agglomerative split (this prevents A~B~C chaining) → centroid pruning → merge of groups with near-identical centroids → leftovers join a group only if they pass the same membership bar → groups below the cohesion or minimum-size limits are rejected. Files that fit nowhere stay where they are. |
| Confidence | The mean pairwise cosine similarity inside a group. It is a relative indicator, **not** a probability. |
| Naming | TF-IDF contrast + filename token frequency → up to 15 keywords + representative files per cluster. The offline namer combines topic rules ("Job Applications", "Research Papers", "Screenshots"…) with keyword + file-type names. Optionally, one batched LLM call covers all clusters. Every name is validated and made unique. |
| Existing folders | A folder is profiled from its name and up to 12 child names (no recursion). If a group matches an existing folder, it is offered as a suggestion. Using that folder needs explicit approval (right-click the group). |

Defaults: K = 10, threshold = 0.65, minimum group size = 2, Balanced. Conservative and Aggressive shift the threshold and cohesion limits. All of these are starting points, adjustable in Settings.

### Quick Scan vs Smart Scan

* **Smart Scan** (default): limited content extraction + MiniLM embeddings.
* **Quick Scan**: filenames and metadata only. It reuses cached MiniLM vectors when every file already has one; otherwise it uses a fast TF-IDF word/character model.

If `sentence-transformers` is not installed, or the model can't be loaded, the app falls back to the TF-IDF model and says so in **Details**. The fallback groups clearly related files well, but it is weaker at pure synonyms (for example *invoice* vs *electricity bill*).

## Desktop layout

Positions are read and written with Finder's documented AppleScript (`desktop position` of desktop items). Item names are passed as `osascript` arguments, never pasted into script text. Screen size, the visible frame (minus the menu bar and Dock), and the number of displays come from `NSScreen` (PyObjC). Icon size and grid spacing are read from Finder's preferences.

Layouts: **Clean** (apps left, folders right, files along the bottom, centre kept clear), **Category** (one region per group/type), **Compact** (column grid from the right edge), **Balanced** (sections spread evenly). Every icon gets its own grid cell, so icons and labels cannot overlap. Pinned and unselected icons keep their cells, and nothing is placed over them. When there isn't enough room, the extra icons keep their current positions and the preview tells you.

Before applying a layout, SmartDesk AI:

* records the original positions in the operation manifest,
* detects **Sort By** auto-arrangement and **Desktop Stacks**. For auto-arrangement, it asks before switching to *None* and records the change in History. For Stacks, it explains how to turn them off and doesn't change anything itself,
* reads the positions back afterwards and reports any icon Finder didn't keep.

It never writes `.DS_Store` files. If layout fails, file organization still completes.

## Safety

* Analysis is read-only. Changes happen only after **Apply Changes…** and a final dialog that states the exact number of files, folders and icons.
* Files are only **moved**, with atomic no-replace renames (`renamex_np(RENAME_EXCL)` on macOS). Nothing is deleted or overwritten. Name clashes become `name (2).ext` and appear in the preview.
* Sources and destinations must stay inside the approved folder. Symlinks, hidden files, app bundles, aliases and project folders are never moved. `/Applications` and system folders can't be chosen.
* Before applying, every file is checked against its preview fingerprint (size, mtime, inode). Any change requires a new analysis.
* A manifest (operation ID, timestamp, every source and destination path, created folders, original and proposed icon coordinates, Finder settings changed, status) is written to SQLite and to `~/Library/Application Support/SmartDeskAI/manifests/` **before** the first change, and updated after every step.
* If something fails mid-way, the app stops and rolls back completed moves.
* Undo moves a file back only when it is unchanged and its original path is still free. It removes a folder only if this operation created it and it is empty.

## Permissions

| Permission | When | Info.plist key |
|---|---|---|
| Desktop folder | Organize Desktop / Rearrange / Home summary | `NSDesktopFolderUsageDescription` |
| Folder you pick | Organize Folder (native picker grants access) | `NSDocumentsFolderUsageDescription`, `NSDownloadsFolderUsageDescription` |
| Automation → Finder | Reading or moving icons | `NSAppleEventsUsageDescription` |

You don't need Full Disk Access or administrator rights. If a permission is denied, the app explains where to enable it: **System Settings → Privacy & Security → Files and Folders / Automation**. When running from source, the permission belongs to Terminal or your Python executable.

## Optional LLM naming

* **Ollama** (local): `brew install ollama && ollama pull llama3.2:3b`, then choose *Ollama (local)* in Settings.
* **OpenAI** (cloud): save your key in Settings (it goes to the macOS Keychain or Windows Credential Manager), choose *OpenAI (cloud)* and enable cloud naming. After each analysis you see the exact JSON that will be sent (keywords, up to 4 filenames per cluster, counts) and choose **Send** or **Use Offline Names**. No file contents or images are ever sent.

LLM output is parsed as JSON, and every name is validated. Invalid names fall back to offline naming.

## Data locations

| What | Where |
|---|---|
| Database (cache, history, settings) | `~/Library/Application Support/SmartDeskAI/smartdesk.sqlite3` |
| Operation manifests | `~/Library/Application Support/SmartDeskAI/manifests/` |
| Model + demo desktop | `~/Library/Caches/SmartDeskAI/` |
| Logs | `~/Library/Logs/SmartDeskAI/smartdesk.log` |

## Project layout

```
main.py                     entry point (--demo)
benchmark.py                performance measurement on generated files
ui/                         PySide6 views: main window (home, history), organize view, desktop preview, settings
core/                       scanner, extractor, embedder, similarity, clustering, folder namer,
                            organizer, layout engine, undo manager, analyzer (pipeline), settings, demo
integrations/               Finder/AppKit bridge (+ MockFinder), Windows Explorer bridge, platform picker,
                            Ollama/OpenAI client + Keychain/Credential Manager
storage/database.py         SQLite + macOS/Windows data directories
tests/                      unit, GUI smoke (offscreen) and opt-in macOS integration tests
build.sh, build.ps1, SmartDeskAI.spec  PyInstaller packaging (macOS / Windows)
.github/workflows/build.yml Windows build + tests on GitHub Actions
```

## Verification status

Verified in a Linux container (Python 3.11, PySide6 6.12, offscreen Qt):

* 59 automated tests pass. They cover scanning, extraction fallbacks, clustering and anti-chaining, naming, duplicates, empty folders, permission errors, symlinks, moves, undo, partial-failure rollback, files changing between preview and apply, layout geometry and overlap checks, Finder override/Stacks/permission handling (mocked), and the full GUI flow (analyze → edit → apply → undo).
* Benchmark with the TF-IDF fallback on a container CPU: 50 files ≈ 0.1 s warm, 200 files ≈ 0.3 s warm, 1,000 files ≈ 3.7 s.

**Not verified yet** (needs a Mac; use `tests/macos_integration_test.py`):

* real Finder AppleScript reads and writes, Finder's exact coordinate convention, and Sort By / Stacks detection on your macOS version
* PyObjC screen geometry, Keychain storage and `renamex_np`
* the MiniLM model and its timings on M1 (the container couldn't download it)
* the PyInstaller `.app` build and the permission prompts

If Finder positions icons slightly differently from the preview, the app reports this after applying. Run the integration test with `-s` to see the coordinates Finder reports.
