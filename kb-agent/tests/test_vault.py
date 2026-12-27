import pytest

from kb.vault import iter_notes, parse_note, resolve_note_path, strip_wikilinks


def test_properties_tags_links(vault):
    note = parse_note(vault, vault / "Fruit" / "Apple.md")
    assert note.tags == ["fruit", "red"]
    assert note.aliases == ["Яблуко"]
    assert note.properties["updated"] == "2026-12-01"
    assert note.links == ["Basket", "Pear"]


def test_inline_tag_and_code_line(vault):
    note = parse_note(vault, vault / "Tools" / "Hammer.md")
    assert "heavy" in note.tags
    # рядок "# це не заголовок" усередині ``` не стає тегом
    assert "це" not in note.tags


def test_templates_are_skipped(vault):
    paths = [n.path for n in iter_notes(vault)]
    assert len(paths) == 4
    assert not any(p.startswith("_templates") for p in paths)


def test_strip_wikilinks():
    text = "див. [[Basket|кошик]], [[Apple#Опис]] і [[Pear]]"
    assert strip_wikilinks(text) == "див. кошик, Apple і Pear"


@pytest.mark.parametrize("name", ["../../etc/passwd", "../outside", "/etc/passwd",
                                  "Fruit/../../x", "_templates/Template"])
def test_resolve_rejects_outside_or_hidden(vault, name):
    with pytest.raises((ValueError, FileNotFoundError)):
        resolve_note_path(vault, name)


def test_resolve_by_name_and_path(vault):
    assert resolve_note_path(vault, "Apple").name == "Apple.md"
    assert resolve_note_path(vault, "Tools/Basket.md").name == "Basket.md"
    assert resolve_note_path(vault, "[[Pear#Сезон]]").name == "Pear.md"
