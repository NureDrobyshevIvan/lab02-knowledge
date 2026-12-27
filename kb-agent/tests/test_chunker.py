from kb.chunker import chunk_note, list_headings
from kb.vault import Note, parse_note


def test_split_by_headings(vault):
    note = parse_note(vault, vault / "Fruit" / "Apple.md")
    chunks = chunk_note(note)
    # вступ під заголовком першого рівня теж стає фрагментом
    assert [c.heading for c in chunks] == [
        "Apple", "Apple > Опис", "Apple > Зберігання", "Apple > Зберігання > Холодильник"]
    assert chunks[1].id == "Fruit/Apple.md::1"
    # у тексті для ембединга є контекст, а [[ ]] прибрано
    assert "Нотатка: Apple" in chunks[1].embed_text
    assert "[[" not in chunks[1].embed_text


def test_code_block_is_not_heading(vault):
    note = parse_note(vault, vault / "Tools" / "Hammer.md")
    assert "це не заголовок" not in " ".join(list_headings(note.body))
    chunks = chunk_note(note)
    assert any("nail --hit" in c.text for c in chunks)


def test_long_section_is_split_at_paragraphs():
    paras = [f"Абзац номер {i}. " + "слово " * 20 for i in range(6)]
    body = "# Довга\n\n## Розділ\n\n" + "\n\n".join(paras)
    note = Note(path="Long.md", title="Довга", body=body)
    chunks = chunk_note(note, max_chars=300)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.heading == "Довга > Розділ" for c in chunks)
