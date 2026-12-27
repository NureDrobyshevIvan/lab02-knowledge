"""Запуск запитів експерименту в режимах oneshot, rag і agent.

uv run python run_experiment.py            # усі запити
uv run python run_experiment.py B D        # лише запити типів B і D

Запити лежать в experiment/queries.json: [{"type": "B", "goal": "..."}].
"""

import json
import sys
from pathlib import Path

from main import run_mode, save_trace

QUERIES = Path("experiment/queries.json")
OUT = Path("experiment/results.json")
MODES = ["oneshot", "rag", "agent"]


def main() -> None:
    queries = json.loads(QUERIES.read_text(encoding="utf-8"))
    wanted = set(sys.argv[1:])
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

    for q in queries:
        if wanted and q["type"] not in wanted:
            continue
        print(f"\n===== {q['type']}: {q['goal']}")
        entry = {"goal": q["goal"]}
        for mode in MODES:
            state, embed_calls, seconds = run_mode(q["goal"], mode)
            path = save_trace(state, mode, embed_calls, seconds)
            entry[mode] = {"answer": state.final_answer, "llm_calls": state.llm_calls,
                           "steps": state.step, "embedding_calls": embed_calls,
                           "stop_reason": state.stop_reason,
                           "seconds": round(seconds, 2), "trace": path.name}
        results[q["type"]] = entry
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
