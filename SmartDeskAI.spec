# PyInstaller spec for SmartDesk AI.
#   macOS:   ./build.sh       -> dist/SmartDesk AI.app   (Apple Silicon)
#   Windows: .\build.ps1      -> dist\SmartDesk AI\SmartDesk AI.exe
# PyInstaller cannot cross-compile: build each platform on that platform.
import os
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"
# macOS: arm64 (Apple Silicon) by default; SMARTDESK_ARCH=x86_64 on an Intel Mac.
MAC_ARCH = os.environ.get("SMARTDESK_ARCH", "arm64")

def _safe(fn, *args, **kw):
    """Intel Macs build without sentence-transformers/transformers (no PyTorch)."""
    try:
        return fn(*args, **kw)
    except Exception as exc:
        print(f"SmartDesk: skipping {args[0]}: {exc}")
        return []


hidden = (_safe(collect_submodules, "sentence_transformers") + collect_submodules("sklearn.cluster")
          + ["faiss", "fitz", "pymupdf", "docx", "pptx", "openpyxl", "pillow_heif"])
if IS_MAC:
    hidden += ["keyring.backends.macOS", "AppKit", "Foundation"]
if IS_WIN:
    hidden += ["keyring.backends.Windows", "win32ctypes.core", "comtypes",
               "integrations.windows_desktop",
               # faiss picks its AVX2/AVX512 build at runtime via importlib
               "faiss.swigfaiss_avx2", "faiss.swigfaiss_avx512", "faiss.swigfaiss_avx512_spr"]
datas = (_safe(collect_data_files, "sentence_transformers")
         + _safe(collect_data_files, "transformers", include_py_files=False))
# transformers imports kernels, which reads a bundled JSON file at import time; without it
# the AI model silently fails to load in the packaged app.
datas += _safe(collect_data_files, "kernels")
# Optional local LLM (llama-cpp-python): its shared library and chat templates.
binaries = _safe(collect_dynamic_libs, "llama_cpp")
datas += _safe(collect_data_files, "llama_cpp")
hidden += _safe(collect_submodules, "llama_cpp")
# Models shipped inside the app (fetched by tools/fetch_models.py before the build), so
# nothing has to be downloaded after unzipping.
if os.path.isdir("models"):
    for _root, _dirs, _files in os.walk("models"):
        for _f in _files:
            if not _f.endswith(".part"):
                datas.append((os.path.join(_root, _f), _root))
    print("SmartDesk: bundling", sorted(os.listdir("models")))

a = Analysis(
    ["main.py"],
    pathex=["."],
    hiddenimports=hidden,
    datas=datas,
    binaries=binaries,
    excludes=["tkinter", "matplotlib", "IPython", "PySide6.QtWebEngineCore",
              "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick3D",
              "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization"],
    noarchive=False,
)
if IS_MAC and MAC_ARCH == "x86_64":
    # faiss, scikit-learn and torch each bundle a libomp.dylib. PyInstaller keeps one
    # of them, and on Intel Macs the one it picks can be too old for faiss
    # ("Symbol not found: ___kmpc_dispatch_deinit"). Ship the newest copy for all
    # three: libomp is backwards compatible.
    def _omp_score(path):
        with open(path, "rb") as fh:
            data = fh.read()
        return (b"__kmpc_dispatch_deinit" in data, len(data))

    _omp = [src for dest, src, kind in a.binaries if dest.endswith("libomp.dylib")]
    if _omp:
        _best = max(_omp, key=_omp_score)
        print(f"SmartDesk: using {_best} for every bundled libomp.dylib")
        a.binaries = [(d, _best if d.endswith("libomp.dylib") else s, k) for d, s, k in a.binaries]

pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="SmartDesk AI",
          console=False, target_arch=MAC_ARCH if IS_MAC else None, codesign_identity=None,
          version="version_info.txt" if IS_WIN else None)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="SmartDesk AI")

if IS_MAC:
    app = BUNDLE(
        coll,
        name="SmartDesk AI.app",
        bundle_identifier="ai.smartdesk.organizer",
        info_plist={
            "CFBundleName": "SmartDesk AI",
            "CFBundleDisplayName": "SmartDesk AI",
            "CFBundleShortVersionString": "1.1.1",
            "CFBundleVersion": "1.1.1",
            "LSMinimumSystemVersion": "12.0",
            "LSArchitecturePriority": [MAC_ARCH],
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,
            "NSDesktopFolderUsageDescription":
                "SmartDesk AI reads your Desktop to suggest folders and a tidy icon layout. "
                "Nothing is moved without your approval.",
            "NSDocumentsFolderUsageDescription":
                "SmartDesk AI organizes folders you choose inside Documents.",
            "NSDownloadsFolderUsageDescription":
                "SmartDesk AI organizes folders you choose inside Downloads.",
            "NSAppleEventsUsageDescription":
                "SmartDesk AI asks Finder to read and set desktop icon positions when you "
                "apply a layout.",
        },
    )
