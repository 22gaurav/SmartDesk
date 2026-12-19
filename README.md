# SmartDesk AI

An intelligent desktop and folder organizer for macOS (Apple Silicon and Intel) and Windows 10/11 (x64). Free and open source (MIT).

SmartDesk AI looks at your loose files: their names, a little of their content, and their metadata. It groups related files using local semantic embeddings and suggests meaningful folder names. It can also tidy your real desktop icons (Finder on macOS, File Explorer on Windows) into a clean layout. Every change is previewed first, nothing happens until you approve it, and everything can be undone.

* **Organize Desktop** (Mode A): groups loose desktop files into new folders, then lays out the remaining icons.
* **Organize Folder** (Mode B): does the same inside any folder you pick. Subfolders are optional and off by default.
* **Rearrange Desktop** (Mode C): moves icons only. No files are touched.
* **Tell it what you want** (new in 1.1): type instructions such as *"create one folder for the applications I made, another for my receipts, and another for document images"*, then refine the plan with *"merge Projects and Applications"*, *"keep screenshots outside all folders"*, *"organize receipts by year"* or *"do not move Python files"*. A small local AI model (llama.cpp or Ollama) understands free-form wording; common phrasings work without any model.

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

The Desktop folder is found with `SHGetKnownFolderPath`, so a OneDrive-redirected Desktop works. Hidden/system files (`desktop.ini`, `Thumbs.db`) and Windows reserved names (`CON`, `COM1`, …) are skipped.

**Icon arrangement on Windows (fixed in 1.1).** The desktop shows more than the files in your Desktop folder: Public Desktop shortcuts (`C:\Users\Public\Desktop`) and system icons such as Recycle Bin and This PC. Version 1.0 laid out only the files it scanned, so these other icons kept their cells, new positions were written on top of them, and with *Align icons to grid* on, Explorer pushed the colliding icons to other free cells. Icons were also moved one at a time, so an icon could be bumped by one that had not moved yet. Now SmartDesk AI:

* lists every icon Explorer shows (user, OneDrive-redirected, Public Desktop and system icons) and arranges them all (system icons first, like Windows does); only files in your own Desktop folder are ever moved as files,
* moves all icons in one `SelectAndPositionItems` call, then re-checks each icon and retries the few that did not land,
* uses per-monitor DPI awareness (physical pixels, like Explorer), each monitor's work area (taskbar on any edge), Explorer's own grid spacing and icon size, and places icons on other monitors when the main one is full,
* moves icons that are off-screen back into view, never overlaps two icons, asks before turning off *Auto arrange icons* (recorded in History) and keeps *Align icons to grid* on, since the layout already sits on Explorer's grid,
* reads all positions back afterwards and reports any icon that is not where it should be.

## Tests

```bash
python -m pytest -q tests                      # 120+ tests: temp folders + mock Finder, never the real Desktop
python benchmark.py                            # time, peak RAM and grouping quality: 50 / 500 / 2000 files
python benchmark.py --low-memory --sizes 500   # low-memory mode
SMARTDESK_LLM_MODEL=/path/model.gguf python -m pytest -s tests/test_local_llm.py -k real   # real local LLM
SMARTDESK_MACOS_IT=1 python -m pytest -s tests/macos_integration_test.py          # real Finder, read-only
SMARTDESK_MACOS_IT=1 SMARTDESK_MACOS_IT_WRITE=1 python -m pytest -s tests/macos_integration_test.py
```

The write variant creates **one** file named `SmartDesk-IT-xxxx.txt` on the Desktop, moves only that icon, checks the result, and then sends that file to the Trash.

---

## How it works

```
scan (metadata only) → your rules claim files (deterministic checks → embeddings → OCR only if needed)
   → limited extraction + image features → MiniLM embeddings (cached in SQLite, batched)
   → remaining loose files: FAISS / NumPy top-K neighbours → similarity graph → anti-chaining split
   → prune / merge / reject weak groups → near-duplicate images kept together (perceptual hash)
   → keyword summary → folder names → your plan edits (merge / rename / by year / split)
   → editable preview → confirmation → manifest → safe moves → icon layout → verify
```

| Step | Details |
|---|---|
| Scanning | `os.scandir` + `lstat`. Symlinks are never followed. Hidden and system files are skipped. Projects, Git repos, venvs and bundles are never entered. iCloud-only files (dataless) are skipped instead of downloaded. |
| Extraction | PDF: first 3 pages (PyMuPDF). DOCX: first paragraphs. PPTX: first 6 slides. XLSX/CSV: first rows. Text and code: first 2,000 characters, favouring comments, docstrings and identifiers. Images: EXIF via Pillow (HEIC via pillow-heif), plus thumbnail features: a 64-bit perceptual hash (near-duplicates) and a "looks like a document" score (light paper, low colour, text edges) that recognises scans and photographed receipts without OCR. OCR (pytesseract or rapidocr, if installed) runs only when an instruction needs the text of a document image. Archives: member names. Audio/video: Spotlight metadata (`mdls`). Any failure falls back to the filename. Uncached files are read by a small thread pool (2–4 at a time). |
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

## Instructions and the local AI model

Type an instruction above the preview and press **Apply Instruction**. Each instruction becomes a rule in the list below the box (oldest first; remove any of them at any time). The preview updates in well under a second, because it reuses the scan and embeddings already in memory.

How a plan is built (the LLM never classifies files one by one):

1. **Scan** files and metadata (incremental: unchanged files reuse their cached text and embeddings).
2. **Your rules** claim files: *create a folder for X*, *keep X where it is*. Checks are deterministic first (file type, extension, name and content keywords, image document score, project markers), then semantic (the request is embedded with the same MiniLM model and compared with the files, with an absolute floor and a margin over the rest of the folder so vague wording never sweeps up unrelated files). Later instructions win over earlier ones. Inside one instruction a file goes to its best match; near-ties are sent to the LLM in **one** batched question.
3. **Everything else** is grouped automatically with the embedding clusters (unchanged from 1.0, now with near-duplicate image grouping). Automatic grouping only moves loose files; folders, apps and project folders are moved only when you ask (for example *"the applications I made"* = software project folders, installers and app bundles, moved intact).
4. **Plan edits** are applied last: merge, rename, organize by year / month / type, separate personal and office documents.
5. **Preview → Apply → Undo**, exactly as before. A rule folder whose name already exists (e.g. *"put invoices in Bills"*) uses that folder, and the preview says *Existing folder*.

**Without a model**, a built-in parser understands the common phrasings (create/put/move, another for…, merge, rename, keep/leave/do not move, by year/month/type, separate A and B). **With a model**, anything else is understood too.

| Engine | Setup | Notes |
|---|---|---|
| llama.cpp (default) | Release builds include the engine and the 1.5B model (nothing to download). From source: `pip install -r requirements-llm.txt`, then `python tools/fetch_models.py` or **Settings → Local AI model → Download Model** | Qwen2.5 1.5B Instruct Q4_K_M (~1.1 GB, ~1.5 GB RAM while loaded), or Qwen2.5 0.5B (~0.4 GB) in low-memory mode, or any `.gguf` file you choose. GPU offload (Metal on Apple Silicon, CUDA/Vulkan builds) is used automatically when available. |
| Ollama | `ollama pull qwen2.5:1.5b`, choose **Ollama** in Settings | Uses your running Ollama; SmartDesk asks it to unload the model after the idle time. |

The model loads on first use and is unloaded after **Unload when idle** (default 120 s). **Low-memory mode** (on by default below 6 GB RAM) uses the 0.5B model, smaller batches and fewer parallel reads, and releases the embedding model before loading the LLM so only one AI model is in memory at a time.

Safety: the model sees your instruction, current folder names and, for ambiguous files, only names, types and keywords. Its output must match a JSON schema (enforced as a grammar by llama.cpp / Ollama) and is validated again (`core/instructions.validate_operations`: known operations and categories only, safe folder names, no paths). It never runs commands and never touches files; it can only change the preview.

### Optional LLM folder naming

* **Local LLM**: choose *Local LLM* as the naming provider; one batched call names all automatic groups.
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
core/                       scanner, extractor, image features, embedder, similarity, clustering,
                            instructions (parser + schema), rules (matching), planner (hybrid pipeline),
                            folder namer, organizer, layout engine, undo manager, analyzer, resources,
                            settings, demo
integrations/               Finder/AppKit bridge (+ MockFinder), Windows Explorer bridge, platform picker,
                            local LLM (llama.cpp / Ollama), Ollama/OpenAI naming client + key storage
storage/database.py         SQLite + macOS/Windows data directories
tests/                      unit, GUI smoke (offscreen) and opt-in macOS integration tests
build.sh, build.ps1, SmartDeskAI.spec  PyInstaller packaging (macOS / Windows)
.github/workflows/build.yml Windows build + tests on GitHub Actions
```

## Verification status

Checked by CI (`.github/workflows/build.yml`) on every push:

* **Linux** (offscreen Qt): the full suite passes, including the instruction parser, planner, local-LLM validation and the GUI flow (analyze → instruction → apply → undo).
* **Windows** (windows-latest): the full suite passes, including the real Explorer tests. Every visible icon is listed (user, Public Desktop and system icons) and a full layout round trip moves the icons and checks they land where planned.
* **macOS** arm64 (MiniLM) and Intel (TF-IDF fallback): the full suite passes and the packaged app passes `--selftest`.
* **ai-quality** job (real MiniLM and real Qwen2.5 GGUF models through llama.cpp, CPU only):
  * Qwen2.5 0.5B Q4_K_M: an instruction parses in about 14 s and adds about 0.7 GB RAM. Qwen2.5 1.5B Q4_K_M: about 23 s, about 1.9 GB. The deterministic rule parser handles most instructions first, so the model only runs for phrasing the parser can't read. All model answers are revalidated against the schema.
  * MiniLM grouping on synthetic desktops: pairwise F1 0.97 at 50 files, about 0.87–0.88 at 500–2,000 files. A cold 2,000-file run takes about 57 s (embedding-bound) and peaks around 950 MB. Rules precision and recall on the demo desktop: 1.00.
* Local TF-IDF benchmark (container CPU): F1 1.00 from 50 to 5,000 files; 5,000 files in about 9.4 s cold with a peak of about 1.5 GB.

Still needs a real Mac by hand: Finder's exact coordinate convention on your macOS version and the permission prompts (use `tests/macos_integration_test.py -s`). If Finder positions icons slightly differently from the preview, the app reports this after applying.
