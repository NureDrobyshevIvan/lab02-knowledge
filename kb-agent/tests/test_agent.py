import pytest

from agent.errors import DecisionError
from agent.loop import run_agent
from agent.reasoning import parse_decision
from agent.validator import validate_decision


def scripted(decisions):
    queue = iter(decisions)
    return lambda goal, observations, step, max_steps: next(queue)


@pytest.mark.parametrize("decision", [
    {"action": "delete_note", "arguments": {"path": "Fruit/Apple.md"}},
    {"action": "search_knowledge", "arguments": {}},
    {"action": "search_knowledge", "arguments": {"query": "x", "limit": "5"}},
    {"action": "read_note", "arguments": {"path": 42}},
    {"action": "finish"},
])
def test_validator_rejects(decision):
    with pytest.raises(DecisionError):
        validate_decision(decision)


def test_validator_accepts_optional_tag():
    validate_decision({"action": "search_knowledge", "arguments": {"query": "x", "tag": "git"}})
    validate_decision({"action": "search_knowledge", "arguments": {"query": "x", "tag": None}})


def test_bad_json_is_decision_error():
    with pytest.raises(DecisionError):
        parse_decision("not a json")


def test_search_read_finish(tools):
    decide = scripted([
        {"action": "search_knowledge", "arguments": {"query": "плетений кошик догляд"}},
        {"action": "read_note", "arguments": {"path": "Tools/Basket.md"}},
        {"action": "finish", "arguments": {"answer": "Кошик сушать [[Basket#Догляд]]"}},
    ])
    state = run_agent("Як доглядати за кошиком?", tools, decide=decide)
    assert state.stop_reason == "finish" and state.llm_calls == 3
    assert state.observations[0].startswith("<fragment")
    assert state.observations[1].startswith("<note")


def test_rejected_action_becomes_observation(tools):
    decide = scripted([
        {"action": "delete_note", "arguments": {"path": "Fruit/Apple.md"}},
        {"action": "finish", "arguments": {"answer": "ok"}},
    ])
    state = run_agent("Тест", tools, decide=decide)
    assert state.observations[0].startswith("ERROR: unknown action")
    assert (tools.vault / "Fruit" / "Apple.md").exists()


def test_path_outside_vault_through_agent(tools):
    decide = scripted([
        {"action": "read_note", "arguments": {"path": "../../etc/passwd"}},
        {"action": "finish", "arguments": {"answer": "ok"}},
    ])
    state = run_agent("Тест", tools, decide=decide)
    assert state.observations[0].startswith("ERROR: path outside the vault")


def test_stops_at_max_steps(tools):
    def endless(goal, observations, step, max_steps):
        return {"action": "search_knowledge", "arguments": {"query": "кошик"}}

    state = run_agent("Цикл", tools, decide=endless, max_steps=3)
    assert state.stop_reason == "max_steps"
    assert state.step == 3
