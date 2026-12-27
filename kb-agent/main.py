import argparse
import json
import time
from pathlib import Path

from agent.loop import MAX_STEPS, run_agent
from agent.state import AgentState
from baseline import one_shot_answer, rag_answer, retrieve
from kb.tools import build_tools


def save_trace(state: AgentState, mode: str, embed_calls: int, seconds: float) -> Path:
    Path("traces").mkdir(exist_ok=True)
    path = Path("traces") / f"trace_{mode}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "mode": mode,
        "goal": state.goal,
        "stop_reason": state.stop_reason,
        "steps": state.step,
        "llm_calls": state.llm_calls,
        "embedding_calls": embed_calls,
        "seconds": round(seconds, 2),
        "final_answer": state.final_answer,
        "trace": state.trace,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def run_mode(goal: str, mode: str, max_steps: int = MAX_STEPS) -> tuple[AgentState, int, float]:
    """Повертає стан з відповіддю, кількість викликів ембедингів і час."""
    started = time.perf_counter()
    if mode == "oneshot":
        state = AgentState(goal=goal, llm_calls=1, finished=True, stop_reason="oneshot")
        state.final_answer = one_shot_answer(goal)
        return state, 0, time.perf_counter() - started

    tools = build_tools()
    if mode == "rag":
        fragments = retrieve(goal, tools)
        state = AgentState(goal=goal, llm_calls=1, finished=True, stop_reason="rag")
        state.trace = [{"step": 1, "action": "search_knowledge",
                        "arguments": {"query": goal}, "observation": fragments}]
        state.final_answer = rag_answer(goal, fragments)
    else:
        state = run_agent(goal, tools, max_steps=max_steps)
    return state, tools.store.embedder.calls, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description="Агент з базою знань Obsidian + Chroma")
    parser.add_argument("goal", help="питання до бази знань у лапках")
    parser.add_argument("--mode", choices=["oneshot", "rag", "agent"], default="agent")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()

    state, embed_calls, seconds = run_mode(args.goal, args.mode, args.max_steps)
    print("\nFINAL ANSWER:\n" + (state.final_answer or ""))
    print(f"\n[{args.mode}] steps: {state.step}, LLM calls: {state.llm_calls}, "
          f"embedding calls: {embed_calls}, stop: {state.stop_reason}, time: {seconds:.2f} s")
    print(f"trace saved: {save_trace(state, args.mode, embed_calls, seconds)}")


if __name__ == "__main__":
    main()
