"""Local LLM manager with a fake backend: lazy load, idle unload, validation."""
import json
import os
import time

import pytest

from integrations.local_llm import LocalLLM, LLMUnavailable, _loads


class FakeBackend:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.loaded = False
        self.loads = self.unloads = 0
        self.messages = None

    def available(self):
        return True, ""

    def load(self):
        if not self.loaded:
            self.loaded, self.loads = True, self.loads + 1

    def unload(self):
        if self.loaded:
            self.loaded, self.unloads = False, self.unloads + 1

    def chat_json(self, messages, schema, max_tokens=700):
        self.load()
        self.messages, self.schema = messages, schema
        return self.reply(messages) if callable(self.reply) else self.reply


def test_parse_instruction_validates_and_never_executes():
    reply = {"operations": [
        {"op": "create_group", "name": "Bills", "groups": [], "categories": ["receipt"],
         "extensions": [], "keywords": [], "description": "bills", "by": "", "subgroups": []},
        {"op": "run_shell", "name": "rm -rf ~"}]}
    llm = LocalLLM(FakeBackend(reply), idle_seconds=0)
    ops, problems = llm.parse_instruction("put my bills in Bills", ["Receipts"])
    assert [o.op for o in ops] == ["create_group"] and ops[0].name == "Bills"
    assert problems and "run_shell" in problems[0]
    # The instruction is sent as data, with the current folder names in the system prompt.
    msgs = llm.backend.messages
    assert msgs[-1]["content"] == "put my bills in Bills" and "Receipts" in msgs[0]["content"]


def test_idle_unload_releases_the_model():
    be = FakeBackend({"operations": []})
    llm = LocalLLM(be, idle_seconds=0.2)
    llm.parse_instruction("x", [])
    assert be.loaded
    time.sleep(0.5)
    assert not be.loaded and be.unloads == 1
    llm.parse_instruction("y", [])
    assert be.loads == 2


def test_before_load_hook_runs_once_per_load():
    calls = []
    be = FakeBackend({"names": {"1": "A"}})
    llm = LocalLLM(be, idle_seconds=0, before_load=lambda: calls.append(1))
    llm.name_clusters([{"cluster_id": 1, "keywords": ["a"], "representative_files": [],
                        "file_count": 2}])
    llm.name_clusters([{"cluster_id": 1, "keywords": ["a"], "representative_files": [],
                        "file_count": 2}])
    assert calls == [1]


def test_decide_only_accepts_known_ids_and_options():
    reply = {"decisions": {"1": "Receipts", "2": "Hacked", "99": "Receipts"}}
    llm = LocalLLM(FakeBackend(reply), idle_seconds=0)
    out = llm.decide("q", [{"id": "1", "name": "a.jpg"}, {"id": "2", "name": "b.jpg"}],
                     ["Receipts", "Document Images"])
    assert out == {"1": "Receipts"}


def test_loads_tolerates_wrapping_text():
    assert _loads('Sure! {"operations": []} hope this helps') == {"operations": []}
    with pytest.raises(LLMUnavailable):
        _loads("no json here")


def test_make_local_llm_off_and_missing_model(monkeypatch, tmp_path):
    from core.settings import Settings
    from integrations import local_llm

    s = Settings()
    s.llm_backend = "Off"
    assert local_llm.make_local_llm(s) is None
    s.llm_backend = "llama.cpp"
    s.llm_model_path = str(tmp_path / "missing.gguf")
    llm = local_llm.make_local_llm(s)
    ok, why = llm.available()
    assert not ok and why


# ----------------------------------------------------------------------------- real model
MODEL = os.environ.get("SMARTDESK_LLM_MODEL")


@pytest.mark.skipif(not MODEL, reason="set SMARTDESK_LLM_MODEL=/path/to/model.gguf")
def test_real_llama_cpp_model_understands_instructions():
    """Runs in CI with Qwen2.5 0.5B/1.5B (Q4_K_M) through llama-cpp-python."""
    from pathlib import Path

    from core.resources import current_rss_mb
    from integrations.local_llm import LlamaCppBackend

    llm = LocalLLM(LlamaCppBackend(Path(MODEL), n_ctx=2048), idle_seconds=0)
    rss0 = current_rss_mb()
    t = time.perf_counter()
    ops, problems = llm.parse_instruction(
        "In this folder, create one folder containing all the applications I made, another "
        "for all my receipts, and another for all document images.", [])
    first = time.perf_counter() - t
    print(f"\nload+parse {first:.1f}s, RSS +{current_rss_mb() - rss0:.0f} MB, ops:",
          [o.describe() for o in ops], problems)
    assert ops and all(o.op == "create_group" for o in ops)
    cats = {c for o in ops for c in o.match.categories}
    assert "receipt" in cats
    edits = {
        "Merge the Projects and Applications folders.": "merge_groups",
        "Do not move Python files.": "exclude",
        "Rename Programming to Development.": "rename_group",
        "Organize receipts by year.": "split_group",
    }
    hits = 0
    for text, op in edits.items():
        t = time.perf_counter()
        got, _ = llm.parse_instruction(text, ["Projects", "Applications", "Programming",
                                              "Receipts"])
        print(f"{text!r} -> {[o.describe() for o in got]} in {time.perf_counter() - t:.1f}s")
        hits += bool(got) and got[0].op == op
    assert hits >= 3
    names = llm.name_clusters([{"cluster_id": 1, "keywords": ["invoice", "receipt", "payment"],
                                "representative_files": ["invoice_march.pdf"], "file_count": 3}])
    print("names:", names)
    assert names.get("1")
    decided = llm.decide("Which folder?", [{"id": "0", "name": "invoice_march.pdf"},
                                           {"id": "1", "name": "IMG_2041.jpg"}],
                         ["Receipts", "Photos"])
    print("decisions:", decided)
    assert decided.get("0") == "Receipts"
    llm.unload()
    assert not llm.loaded
