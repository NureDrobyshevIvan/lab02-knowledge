from kb.tools import KnowledgeTools


def test_search_returns_fragments_with_sources(tools):
    result = tools.search_knowledge("плетений кошик догляд")
    assert result.startswith("<fragment")
    assert 'source="[[Basket#' in result
    assert 'path="Tools/Basket.md"' in result


def test_threshold_gives_not_found(tools):
    strict = KnowledgeTools(tools.store, tools.vault, max_distance=0.01)
    result = strict.search_knowledge("рецепт борщу")
    assert result.startswith("NOT_FOUND")
    assert "best distance" in result


def test_read_note_and_errors(tools):
    assert 'path="Fruit/Apple.md"' in tools.read_note("Apple")
    assert tools.read_note("Неіснуюча").startswith("NOT_FOUND")
    assert tools.read_note("../../.ssh/id_rsa").startswith("ERROR")
    assert tools.read_note("/etc/passwd").startswith("ERROR")
