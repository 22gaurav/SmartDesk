"""Settings: analysis thresholds, naming provider, privacy, appearance, demo mode."""
from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QProgressBar, QPushButton, QScrollArea, QSpinBox, QVBoxLayout,
                               QWidget)

from core.settings import AGGRESSIVENESS, LAYOUT_STYLES, LLM_BACKENDS, NAMING_PROVIDERS
from integrations import llm_client
from integrations import local_llm


class SettingsView(QWidget):
    def __init__(self, ctx, on_theme=None, on_demo=None, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.on_theme = on_theme or (lambda _: None)
        self.on_demo = on_demo or (lambda _: None)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 16)
        title = QLabel("Settings")
        title.setObjectName("PageTitle")
        outer.addWidget(title)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        body = QWidget()
        self.form = QVBoxLayout(body)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        self._build()
        self.load()

    def _group(self, title: str) -> QFormLayout:
        box = QGroupBox(title)
        form = QFormLayout(box)
        self.form.addWidget(box)
        return form

    def _build(self) -> None:
        f = self._group("Analysis")
        self.scan_mode = QComboBox()
        self.scan_mode.addItems(["Smart", "Quick"])
        self.aggr = QComboBox()
        self.aggr.addItems(list(AGGRESSIVENESS))
        self.top_k = QSpinBox()
        self.top_k.setRange(2, 50)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.2, 0.95)
        self.threshold.setSingleStep(0.01)
        self.min_group = QSpinBox()
        self.min_group.setRange(2, 20)
        self.recursive = QCheckBox("Include subfolders when organizing a folder")
        self.sample = QCheckBox("Peek at a few names inside existing folders")
        f.addRow("Default scan", self.scan_mode)
        f.addRow("Organization style", self.aggr)
        f.addRow("Neighbours (K)", self.top_k)
        f.addRow("Similarity threshold", self.threshold)
        f.addRow("Minimum group size", self.min_group)
        f.addRow(self.recursive)
        f.addRow(self.sample)
        note = QLabel("Defaults (K=10, threshold 0.65, min 2) are starting points; adjust them "
                      "if groups are too broad or too narrow.")
        note.setWordWrap(True)
        note.setObjectName("Subtitle")
        f.addRow(note)

        n = self._group("Folder naming")
        self.provider = QComboBox()
        self.provider.addItems(NAMING_PROVIDERS)
        self.ollama_url = QLineEdit()
        self.ollama_model = QLineEdit()
        self.openai_model = QLineEdit()
        self.cloud = QCheckBox("Allow sending cluster keywords and sample filenames to OpenAI")
        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.Password)
        self.api_key.setPlaceholderText(f"sk-…  (stored in {llm_client.KEYSTORE_NAME})")
        key_row = QHBoxLayout()
        key_row.addWidget(self.api_key, 1)
        save_key = QPushButton("Save Key")
        save_key.clicked.connect(self.save_key)
        del_key = QPushButton("Remove")
        del_key.clicked.connect(self.remove_key)
        key_row.addWidget(save_key)
        key_row.addWidget(del_key)
        test = QPushButton("Test Ollama Connection")
        test.clicked.connect(self.test_ollama)
        n.addRow("Provider", self.provider)
        n.addRow("Ollama URL", self.ollama_url)
        n.addRow("Ollama model", self.ollama_model)
        n.addRow(test)
        n.addRow("OpenAI model", self.openai_model)
        n.addRow("OpenAI API key", key_row)
        n.addRow(self.cloud)
        priv = QLabel("Offline keyword naming is always the fallback. Cloud naming never sends "
                      "file contents or images, and shows you the exact data before sending.")
        priv.setWordWrap(True)
        priv.setObjectName("Subtitle")
        n.addRow(priv)

        l = self._group("Local AI model (natural-language instructions)")
        self.llm_backend = QComboBox()
        self.llm_backend.addItems(LLM_BACKENDS)
        self.llm_model = QComboBox()
        self.llm_model.addItem("Automatic (by available memory)", "")
        for key, spec in local_llm.MODELS.items():
            self.llm_model.addItem(spec.label, key)
        self.llm_path = QLineEdit()
        self.llm_path.setPlaceholderText("Optional: your own .gguf model file")
        path_row = QHBoxLayout()
        path_row.addWidget(self.llm_path, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse_model)
        path_row.addWidget(browse)
        dl_row = QHBoxLayout()
        self.download_btn = QPushButton("Download Model")
        self.download_btn.clicked.connect(self.download_model)
        self.test_llm_btn = QPushButton("Test Local Model")
        self.test_llm_btn.clicked.connect(self.test_local_llm)
        dl_row.addWidget(self.download_btn)
        dl_row.addWidget(self.test_llm_btn)
        dl_row.addStretch(1)
        self.dl_progress = QProgressBar()
        self.dl_progress.setVisible(False)
        self.llm_status = QLabel("")
        self.llm_status.setWordWrap(True)
        self.llm_status.setObjectName("Subtitle")
        self.idle = QSpinBox()
        self.idle.setRange(0, 3600)
        self.idle.setSuffix(" s")
        self.idle.setToolTip("Free the model's memory after this long without use (0 = keep).")
        self.low_mem = QCheckBox("Low-memory mode (smaller model, one AI model in memory at a time)")
        self.ocr = QCheckBox("Read text in document images (OCR) when an instruction needs it")
        l.addRow("Engine", self.llm_backend)
        l.addRow("Model", self.llm_model)
        l.addRow("Model file", path_row)
        l.addRow(dl_row)
        l.addRow(self.dl_progress)
        l.addRow("Unload when idle", self.idle)
        l.addRow(self.low_mem)
        l.addRow(self.ocr)
        l.addRow(self.llm_status)
        lnote = QLabel("The model runs on this computer (llama.cpp, or Ollama if you use it). "
                       "It only reads your instructions plus a few file names and keywords, "
                       "never whole files, and it can only propose a plan: nothing changes until "
                       "you approve it. Without a model, common instructions still work.")
        lnote.setWordWrap(True)
        lnote.setObjectName("Subtitle")
        l.addRow(lnote)

        a = self._group("Desktop & appearance")
        self.layout_style = QComboBox()
        self.layout_style.addItems(LAYOUT_STYLES)
        self.theme = QComboBox()
        self.theme.addItems(["System", "Light", "Dark"])
        self.demo = QCheckBox("Demo mode (sample files and a simulated desktop)")
        a.addRow("Default layout", self.layout_style)
        a.addRow("Appearance", self.theme)
        a.addRow(self.demo)

        c = self._group("Data")
        clear = QPushButton("Clear Embedding and Text Caches")
        clear.clicked.connect(self.clear_cache)
        unpin = QPushButton("Unpin All Desktop Icons")
        unpin.clicked.connect(self.unpin_all)
        c.addRow(clear)
        c.addRow(unpin)

        row = QHBoxLayout()
        row.addStretch(1)
        save = QPushButton("Save Settings")
        save.setObjectName("Primary")
        save.clicked.connect(self.save)
        row.addWidget(save)
        self.form.addLayout(row)
        self.form.addStretch(1)

    def load(self) -> None:
        s = self.ctx.settings
        self.scan_mode.setCurrentText(s.scan_mode)
        self.aggr.setCurrentText(s.aggressiveness)
        self.top_k.setValue(s.top_k)
        self.threshold.setValue(s.similarity_threshold)
        self.min_group.setValue(s.min_group_size)
        self.recursive.setChecked(s.recursive)
        self.sample.setChecked(s.sample_existing_folders)
        self.provider.setCurrentText(s.naming_provider)
        self.ollama_url.setText(s.ollama_url)
        self.ollama_model.setText(s.ollama_model)
        self.openai_model.setText(s.openai_model)
        self.cloud.setChecked(s.cloud_naming_enabled)
        self.layout_style.setCurrentText(s.layout_style)
        self.theme.setCurrentText(s.theme)
        self.demo.setChecked(self.ctx.demo)
        self.llm_backend.setCurrentText(s.llm_backend)
        idx = self.llm_model.findData(s.llm_model or "")
        self.llm_model.setCurrentIndex(max(0, idx))
        self.llm_path.setText(s.llm_model_path)
        self.idle.setValue(int(s.llm_idle_unload_s))
        self.low_mem.setChecked(bool(s.low_memory_mode))
        self.ocr.setChecked(bool(s.ocr_enabled))
        self.refresh_llm_status()

    def save(self) -> None:
        s = self.ctx.settings
        if self.provider.currentText().startswith("OpenAI") and self.cloud.isChecked() \
                and not s.cloud_naming_enabled:
            ok = QMessageBox.question(
                self, "Enable cloud naming?",
                "When you analyze, SmartDesk AI will show you the cluster keywords and a few "
                "filenames, and send them to OpenAI only if you press Send. Enable?")
            if ok != QMessageBox.Yes:
                self.cloud.setChecked(False)
        s.scan_mode = self.scan_mode.currentText()
        s.aggressiveness = self.aggr.currentText()
        s.top_k = self.top_k.value()
        s.similarity_threshold = round(self.threshold.value(), 2)
        s.min_group_size = self.min_group.value()
        s.recursive = self.recursive.isChecked()
        s.sample_existing_folders = self.sample.isChecked()
        s.naming_provider = self.provider.currentText()
        s.ollama_url = self.ollama_url.text().strip() or "http://localhost:11434"
        s.ollama_model = self.ollama_model.text().strip() or "qwen2.5:1.5b"
        s.openai_model = self.openai_model.text().strip() or "gpt-4.1-mini"
        s.cloud_naming_enabled = self.cloud.isChecked()
        s.layout_style = self.layout_style.currentText()
        self._store_llm()
        theme_changed = s.theme != self.theme.currentText()
        s.theme = self.theme.currentText()
        demo_changed = s.demo_mode != self.demo.isChecked()
        s.demo_mode = self.demo.isChecked()
        s.save(self.ctx.db)
        if theme_changed:
            self.on_theme(s.theme)
        if demo_changed:
            self.on_demo(s.demo_mode)
        QMessageBox.information(self, "Settings", "Settings saved.")

    # ------------------------------------------------------------------ local LLM
    def _store_llm(self) -> None:
        s = self.ctx.settings
        s.llm_backend = self.llm_backend.currentText()
        s.llm_model = self.llm_model.currentData() or ""
        s.llm_model_path = self.llm_path.text().strip()
        s.llm_idle_unload_s = self.idle.value()
        s.low_memory_mode = self.low_mem.isChecked()
        s.ocr_enabled = self.ocr.isChecked()

    def _model_key(self) -> str:
        key = self.llm_model.currentData() or ""
        if not key:
            key = local_llm.LOW_MEMORY_MODEL if self.low_mem.isChecked() else local_llm.DEFAULT_MODEL
        return key

    def refresh_llm_status(self) -> None:
        self._store_llm()
        llm = local_llm.make_local_llm(self.ctx.settings)
        if llm is None:
            self.llm_status.setText("Off: instructions use the built-in rule parser only.")
            return
        ok, why = llm.available()
        if ok:
            state = "loaded" if llm.loaded else "ready (loads on first use)"
            shipped = " Included with the app." if local_llm.bundled_model_key() else ""
            self.llm_status.setText(f"{llm.name}: {state}.{shipped}")
        else:
            self.llm_status.setText(f"{llm.name}: {why}. Common instructions still work "
                                    "without it.")
        self.download_btn.setVisible(self.llm_backend.currentText() == "llama.cpp"
                                     and not self.llm_path.text().strip() and not ok)

    def browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a GGUF model", "",
                                              "GGUF models (*.gguf)")
        if path:
            self.llm_path.setText(path)
            self.refresh_llm_status()

    def download_model(self) -> None:
        from ui.workers import Worker

        key = self._model_key()
        spec = local_llm.MODELS[key]
        ok = QMessageBox.question(
            self, "Download model?",
            f"Download {spec.label} (about {spec.size_mb} MB) from Hugging Face into "
            f"{local_llm.models_dir()}?\n\nThis is the only time SmartDesk AI downloads "
            "the model; after that it runs offline.")
        if ok != QMessageBox.Yes:
            return
        self.dl_progress.setVisible(True)
        self.dl_progress.setValue(0)
        self.download_btn.setEnabled(False)
        self._worker = Worker(lambda progress, cancelled: local_llm.download_model(
            key, progress, cancelled), self)
        self._worker.progress.connect(lambda _s, f: self.dl_progress.setValue(int(f * 100)))

        def done(path):
            self.dl_progress.setVisible(False)
            self.download_btn.setEnabled(True)
            self.refresh_llm_status()
            QMessageBox.information(self, "Model", f"Model saved to {path}.")

        def failed(message, _exc):
            self.dl_progress.setVisible(False)
            self.download_btn.setEnabled(True)
            QMessageBox.warning(self, "Model", f"Download failed: {message}")

        self._worker.succeeded.connect(done)
        self._worker.failed.connect(failed)
        self._worker.start()

    def test_local_llm(self) -> None:
        from ui.workers import Worker

        self._store_llm()
        llm = local_llm.make_local_llm(self.ctx.settings)
        if llm is None:
            QMessageBox.information(self, "Local model", "The local model is turned off.")
            return
        ok, why = llm.available()
        if not ok:
            QMessageBox.warning(self, "Local model", why)
            return
        self.test_llm_btn.setEnabled(False)
        self.llm_status.setText("Loading the model and asking a test question…")

        def job(progress, cancelled):
            import time

            t = time.perf_counter()
            ops, problems = llm.parse_instruction(
                "Put my receipts in a folder called Bills and keep screenshots outside", [])
            return ops, problems, time.perf_counter() - t

        def done(payload):
            ops, problems, secs = payload
            self.test_llm_btn.setEnabled(True)
            self.refresh_llm_status()
            lines = [o.describe() for o in ops] + [f"(ignored: {p})" for p in problems]
            QMessageBox.information(self, "Local model",
                                    f"{llm.name} answered in {secs:.1f} s:\n\n" + "\n".join(lines))

        def failed(message, _exc):
            self.test_llm_btn.setEnabled(True)
            self.refresh_llm_status()
            QMessageBox.warning(self, "Local model", message)

        self._worker = Worker(job, self)
        self._worker.succeeded.connect(done)
        self._worker.failed.connect(failed)
        self._worker.start()

    def save_key(self) -> None:
        key = self.api_key.text().strip()
        if not key:
            return
        try:
            llm_client.save_api_key(key)
            self.api_key.clear()
            QMessageBox.information(self, "API key", f"API key saved to {llm_client.KEYSTORE_NAME}.")
        except Exception as exc:
            QMessageBox.warning(self, "API key", f"Could not save the key: {exc}")

    def remove_key(self) -> None:
        llm_client.delete_api_key()
        QMessageBox.information(self, "API key", "API key removed.")

    def test_ollama(self) -> None:
        client = llm_client.OllamaClient(self.ollama_url.text().strip(), self.ollama_model.text().strip())
        if client.available():
            QMessageBox.information(self, "Ollama", "Ollama is running.")
        else:
            QMessageBox.warning(self, "Ollama", "Could not reach Ollama. Install it from "
                                "ollama.com, then run:  ollama pull " + client.model)

    def clear_cache(self) -> None:
        self.ctx.db.clear_caches()
        QMessageBox.information(self, "Caches", "Caches cleared.")

    def unpin_all(self) -> None:
        self.ctx.settings.pinned_icons = []
        self.ctx.settings.save(self.ctx.db)
        QMessageBox.information(self, "Pins", "All icons unpinned.")
