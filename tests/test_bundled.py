"""Models shipped inside the app are found without any download."""
import sys

from core.bundled import bundled_gguf, bundled_minilm
from core.settings import Settings
from integrations import local_llm


def test_bundled_model_is_used_when_present(tmp_path, monkeypatch):
    models = tmp_path / "models"
    (models / "all-MiniLM-L6-v2").mkdir(parents=True)
    (models / "all-MiniLM-L6-v2" / "config.json").write_text("{}")
    gguf = models / local_llm.MODELS[local_llm.DEFAULT_MODEL].filename
    with open(gguf, "wb") as fh:          # sparse file: big enough to count as a model
        fh.write(b"GGUF")
        fh.truncate(60 * 2**20)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setattr(local_llm, "cache_dir", lambda: tmp_path / "cache")
    local_llm._SHARED.clear()

    assert bundled_minilm() == models / "all-MiniLM-L6-v2"
    assert bundled_gguf(gguf.name) == gguf
    assert local_llm.bundled_model_key() == local_llm.DEFAULT_MODEL
    assert local_llm.model_path(local_llm.DEFAULT_MODEL) == gguf

    s = Settings()
    s.llm_backend = "llama.cpp"
    s.low_memory_mode = True               # wants the 0.5B model, which isn't shipped
    llm = local_llm.make_local_llm(s)
    assert llm is not None and str(gguf) in str(llm.backend.path)
    local_llm._SHARED.clear()


def test_no_bundle_means_no_bundled_model(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert bundled_minilm() is None
    assert local_llm.bundled_model_key() == ""
