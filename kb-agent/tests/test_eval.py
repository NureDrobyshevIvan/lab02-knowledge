from eval.build_set import check_set
from eval.citations import check_citations
from eval.eval_retrieval import calibrate, evaluate


def test_citations_valid(tools):
    observations = [tools.search_knowledge("плетений кошик догляд")]
    answer = "Кошик сушать [[Basket#Догляд]]. Він є в нотатці [[Basket]]."
    result = check_citations(answer, observations, tools.vault)
    assert result == {"cited": 2, "valid": 2, "invalid": [], "grounded": True}


def test_citations_invalid(tools):
    observations = [tools.search_knowledge("плетений кошик догляд")]
    answer = ("Вигадана нотатка [[Unicorn#Рог]], вигаданий розділ [[Basket#Немає]], "
              "нотатка є, але її не отримано [[Pear#Сезон]].")
    result = check_citations(answer, observations, tools.vault)
    assert result["valid"] == 0 and result["grounded"] is False
    assert len(result["invalid"]) == 3


def test_answer_without_citations_is_not_grounded(tools):
    assert check_citations("Без посилань", [], tools.vault)["grounded"] is False


def test_hit_mrr_and_calibration(tools):
    cases = [
        {"query": "плетений кошик догляд", "expected": ["Tools/Basket.md"]},
        {"query": "груша солодкий сік", "expected": ["Fruit/Pear.md"]},
        {"query": "Kubernetes ingress", "expected": []},
    ]
    report = evaluate(tools.store, cases, k=3)
    assert report["hit_at_k"] == 1.0 and report["mrr"] == 1.0
    assert report["in_scope"] == 2 and report["out_of_scope"] == 1
    cal = calibrate(report["rows"], [0.0, 2.0])
    assert cal["table"][0] == {"threshold": 0.0, "in_kept": 0, "out_accepted": 0}
    assert cal["table"][1] == {"threshold": 2.0, "in_kept": 2, "out_accepted": 1}


def test_check_set_reports_problems(vault):
    cases = [{"query": "a", "expected": ["Fruit/Apple.md"]},
             {"query": "a", "expected": ["Fruit/Missing.md"]}]
    problems = check_set(cases, vault)
    assert any("duplicate" in p for p in problems)
    assert any("Missing.md" in p for p in problems)
    assert any("at least 10" in p for p in problems)
    assert any("at least 2" in p for p in problems)
