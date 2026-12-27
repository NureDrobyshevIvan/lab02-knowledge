import chromadb
import pytest

from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import EmbedderMismatch, KnowledgeStore


def test_index_then_search(vault, store):
    report = index_vault(vault, store)
    assert report.added == 4 and store.count() == report.chunks
    hits = store.search("плетений кошик догляд", k=3)
    assert hits[0].path == "Tools/Basket.md"


def test_first_second_edit_delete_runs(vault, store):
    first = index_vault(vault, store)
    calls = store.embedder.calls
    second = index_vault(vault, store)
    assert (second.added, second.unchanged, second.chunks) == (0, 4, 0)
    # без змін ембединги не рахуються
    assert store.embedder.calls == calls

    note = vault / "Fruit" / "Pear.md"
    note.write_text(note.read_text(encoding="utf-8") + "\n## Новий\n\nНовий абзац.\n",
                    encoding="utf-8")
    (vault / "Tools" / "Hammer.md").unlink()
    third = index_vault(vault, store)
    assert (third.updated, third.deleted, third.unchanged) == (1, 1, 2)
    assert "Tools/Hammer.md" not in store.indexed_hashes()
    # Hammer мав 3 фрагменти і зник, Pear мав 2 і став 3
    assert store.count() == first.chunks - 3 + 1


def test_tag_filter(vault, store):
    index_vault(vault, store)
    hits = store.search("зберігання", k=5, tag="tool")
    assert hits and all(h.path.startswith("Tools/") for h in hits)
    assert store.search("зберігання", k=5, tag="немає-такого") == []


def test_embedder_mismatch_is_detected(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    KnowledgeStore(HashEmbedder(dim=256), "kb_one", client=client)
    with pytest.raises(EmbedderMismatch):
        KnowledgeStore(HashEmbedder(dim=128), "kb_one", client=client)
