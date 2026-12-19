"""SmartDesk AI – intelligent desktop and folder organizer for macOS and Windows.

Run:  python main.py            (real Desktop, macOS or Windows 10/11)
      python main.py --demo     (generated sample desktop, simulated Finder/Explorer)
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Make the package importable when run as a script or from a PyInstaller bundle.
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def setup_logging() -> None:
    from storage.database import log_dir

    handler = RotatingFileHandler(log_dir() / "smartdesk.log", maxBytes=1_000_000, backupCount=3)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler, logging.StreamHandler()])


def selftest(out: Path) -> int:
    """Load the AI stack inside the packaged app and write a JSON report.

    Catches packaging problems (missing data files, clashing OpenMP runtimes between
    faiss and torch) that only show up in a frozen build.
    """
    import json
    import time
    import traceback

    report: dict = {"platform": sys.platform, "frozen": bool(getattr(sys, "frozen", False))}
    try:
        import numpy as np

        import platform

        from core.embedder import LexicalEmbedder, SentenceTransformerEmbedder
        import faiss

        texts = ["invoice for march", "march invoice", "beach holiday photo"]
        # Intel Macs ship without PyTorch (no current builds exist); they use the
        # built-in TF-IDF embedder instead of MiniLM.
        model_optional = sys.platform == "darwin" and platform.machine() == "x86_64"
        if SentenceTransformerEmbedder.is_installed() or not model_optional:
            report["embedder"] = "MiniLM"
            vecs = SentenceTransformerEmbedder().encode(texts)
        else:
            report["embedder"] = "TF-IDF (no PyTorch on Intel Macs)"
            vecs = LexicalEmbedder().encode(texts)
        vecs = np.ascontiguousarray(vecs, dtype="float32")
        faiss.normalize_L2(vecs)
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        scores, ids = index.search(vecs[:1], 3)
        # The two invoice texts must be each other's nearest neighbours (ties allowed).
        report.update(ok=set(ids[0][:2].tolist()) == {0, 1}, dim=int(vecs.shape[1]),
                      nearest=ids[0].tolist(), scores=[round(float(x), 3) for x in scores[0]])
        if sys.platform == "win32":
            from integrations.windows_desktop import WindowsDesktopBridge

            report["desktop"] = str(WindowsDesktopBridge().desktop)
        # Optional pieces: reported, never fatal.
        from core.instructions import parse_instruction
        from integrations.local_llm import llama_cpp_installed

        report["rule_parser"] = len(parse_instruction(
            "one folder for receipts, another for document images").operations) == 2
        from integrations.local_llm import llama_cpp_usable

        report["llama_cpp"] = llama_cpp_installed() and llama_cpp_usable()
        if report["llama_cpp"]:
            import llama_cpp

            report["llama_cpp_gpu"] = bool(llama_cpp.llama_supports_gpu_offload())
        from core.bundled import bundled_minilm
        from integrations.local_llm import bundled_model_key

        report["bundled_minilm"] = bundled_minilm() is not None
        report["bundled_llm"] = bundled_model_key() or None
        # A shipped model needs an engine that runs on this processor.
        llm_ok = not report["bundled_llm"] or report["llama_cpp"]
        if report["bundled_llm"] and report["llama_cpp"]:
            # The shipped model must really answer inside the packaged app.
            from integrations.local_llm import LocalLLM, LlamaCppBackend, model_path

            t0 = time.perf_counter()
            llm = LocalLLM(LlamaCppBackend(model_path(report["bundled_llm"]), n_ctx=2048),
                           idle_seconds=0)
            ops, _ = llm.parse_instruction("Put all my receipts in one folder called Bills.", [])
            llm.unload()
            report["bundled_llm_ops"] = [o.describe() for o in ops]
            report["bundled_llm_seconds"] = round(time.perf_counter() - t0, 1)
            llm_ok = bool(ops)
        report["ok"] = report.get("ok") and report["rule_parser"] and llm_ok
    except Exception:
        report.update(ok=False, error=traceback.format_exc())
    out.write_text(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SmartDesk AI")
    parser.add_argument("--demo", action="store_true", help="use a generated sample desktop")
    parser.add_argument("--screenshot", metavar="PNG", help=argparse.SUPPRESS)
    parser.add_argument("--selftest", metavar="JSON", help=argparse.SUPPRESS)
    parser.add_argument("--probe-llama", action="store_true", help=argparse.SUPPRESS)
    args, _ = parser.parse_known_args(argv)
    if args.probe_llama:                      # run in a child process: may crash
        from integrations.local_llm import probe_llama_cpp

        return probe_llama_cpp()

    setup_logging()
    if args.selftest:                         # used by CI on the packaged app
        return selftest(Path(args.selftest))
    from PySide6.QtWidgets import QApplication

    from ui.context import AppContext
    from ui.main_window import MainWindow, apply_theme

    if sys.platform == "win32":
        # Own taskbar identity (otherwise Windows groups the window under python.exe).
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SmartDeskAI.Organizer")
        except Exception:
            pass
    app = QApplication(sys.argv[:1])
    app.setApplicationName("SmartDesk AI")
    app.setOrganizationName("SmartDeskAI")
    if sys.platform != "darwin":
        app.setStyle("Fusion")
    ctx = AppContext.create(demo=args.demo)
    apply_theme(app, ctx.settings.theme)
    window = MainWindow(ctx)
    window.show()
    if args.screenshot:                       # used for automated UI smoke checks
        from PySide6.QtCore import QTimer

        QTimer.singleShot(800, lambda: (window.grab().save(args.screenshot), app.quit()))
    return app.exec()


if __name__ == "__main__":
    # Python's multiprocessing helpers relaunch this executable in the packaged app;
    # without this, a Smart Scan would open a second SmartDesk AI window.
    multiprocessing.freeze_support()
    sys.exit(main())
