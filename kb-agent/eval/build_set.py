"""Складання eval/retrieval_set.json. Файл порожній, доки немає справжніх нотаток.

uv run python -m eval.build_set add "питання" "Папка/Нотатка.md" ["Папка/Інша.md"]
uv run python -m eval.build_set add "питання поза базою"
uv run python -m eval.build_set check
"""

import argparse
import json
from pathlib import Path

SET_PATH = Path(__file__).with_name("retrieval_set.json")
MIN_IN = 10
MIN_OUT = 2


def load_set(path: Path = SET_PATH) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def save_set(cases: list[dict], path: Path = SET_PATH) -> None:
    path.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_set(cases: list[dict], vault: Path) -> list[str]:
    """Список проблем: порожній список означає, що набір готовий."""
    problems = []
    queries = [c["query"] for c in cases]
    for q in set(queries):
        if queries.count(q) > 1:
            problems.append(f"duplicate query: {q!r}")
    for c in cases:
        for p in c["expected"]:
            if not (vault / p).is_file():
                problems.append(f"no such note in the vault: {p}")
    n_in = sum(1 for c in cases if c["expected"])
    n_out = len(cases) - n_in
    if n_in < MIN_IN:
        problems.append(f"need at least {MIN_IN} queries with an answer, have {n_in}")
    if n_out < MIN_OUT:
        problems.append(f"need at least {MIN_OUT} queries out of scope, have {n_out}")
    return problems


def main() -> None:
    from kb.config import load_config

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add")
    add.add_argument("query")
    add.add_argument("expected", nargs="*")
    sub.add_parser("check")
    args = parser.parse_args()

    vault = load_config().vault_path
    cases = load_set()
    if args.cmd == "add":
        for p in args.expected:
            if not (vault / p).is_file():
                raise SystemExit(f"no such note in the vault: {p}")
        cases.append({"query": args.query, "expected": args.expected})
        save_set(cases)
        print(f"saved, {len(cases)} queries")
        return
    problems = check_set(cases, vault)
    print(f"{len(cases)} queries")
    for p in problems:
        print("-", p)
    if not problems:
        print("ok")


if __name__ == "__main__":
    main()
