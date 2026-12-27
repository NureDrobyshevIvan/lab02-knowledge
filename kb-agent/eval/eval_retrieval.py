"""Оцінювання пошуку: hit@k, MRR і калібрування порогу відстані.

Запуск: uv run python -m eval.eval_retrieval [-k 4]
"""

import argparse
import json
from pathlib import Path

from kb.store import KnowledgeStore

SET_PATH = Path(__file__).with_name("retrieval_set.json")
RESULT_PATH = Path(__file__).with_name("results.json")
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def evaluate(store: KnowledgeStore, cases: list[dict], k: int) -> dict:
    rows = []
    hits_at_k = 0
    reciprocal = 0.0
    n_in = 0
    for case in cases:
        hits = store.search(case["query"], k)
        paths = [h.path for h in hits]
        best = hits[0].distance if hits else None
        row = {"query": case["query"], "expected": case["expected"],
               "top": paths[:3], "rank": None, "best_distance": best,
               "correct_distance": None}
        if case["expected"]:
            n_in += 1
            ranks = [paths.index(p) + 1 for p in case["expected"] if p in paths]
            if ranks:
                rank = min(ranks)
                row["rank"] = rank
                row["correct_distance"] = hits[rank - 1].distance
                hits_at_k += 1
                reciprocal += 1 / rank
        rows.append(row)
    n = n_in or 1
    return {"k": k, "hit_at_k": round(hits_at_k / n, 3), "mrr": round(reciprocal / n, 3),
            "in_scope": n_in, "out_of_scope": len(cases) - n_in, "rows": rows}


def calibrate(rows: list[dict], thresholds: list[float] = THRESHOLDS) -> dict:
    """Для кожного порога: скільки правильних результатів лишилося
    і скільки запитів поза базою хибно прийнято."""
    good = [r["correct_distance"] for r in rows if r["expected"] and r["correct_distance"] is not None]
    bad = [r["best_distance"] for r in rows if not r["expected"] and r["best_distance"] is not None]
    table = []
    for t in thresholds:
        table.append({"threshold": t,
                      "in_kept": sum(d <= t for d in good),
                      "out_accepted": sum(d <= t for d in bad)})
    max_good = max(good) if good else None
    min_bad = min(bad) if bad else None
    suggested = None
    if max_good is not None and min_bad is not None and max_good < min_bad:
        suggested = round((max_good + min_bad) / 2, 3)
    return {"max_correct": max_good, "min_out": min_bad,
            "suggested": suggested, "table": table}


def fmt(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def print_report(report: dict, max_distance: float) -> None:
    print(f"{'rank':>4}  {'best':>6}  {'correct':>7}  {'ok':>3}  query")
    for r in report["rows"]:
        if r["expected"]:
            ok = "yes" if r["correct_distance"] is not None and r["correct_distance"] <= max_distance else "no"
        else:
            ok = "no" if r["best_distance"] is None or r["best_distance"] > max_distance else "YES"
        print(f"{str(r['rank']):>4}  {fmt(r['best_distance']):>6}  "
              f"{fmt(r['correct_distance']):>7}  {ok:>3}  {r['query']}")
    cal = calibrate(report["rows"])
    print(f"\nhit@{report['k']} = {report['hit_at_k']}, MRR = {report['mrr']}")
    print(f"max distance of a correct result: {fmt(cal['max_correct'])}")
    print(f"min best distance out of scope:   {fmt(cal['min_out'])}")
    print(f"suggested threshold (middle of the gap): {cal['suggested']}")
    print("\n| threshold | correct kept | out of scope accepted |")
    print("|---|---|---|")
    for row in cal["table"]:
        print(f"| {row['threshold']:.2f} | {row['in_kept']}/{report['in_scope']} "
              f"| {row['out_accepted']}/{report['out_of_scope']} |")


def main() -> None:
    from kb.config import load_config
    from kb.embedder import GeminiEmbedder

    parser = argparse.ArgumentParser()
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--set", type=Path, default=SET_PATH, help="файл з контрольним набором")
    args = parser.parse_args()

    cases = json.loads(args.set.read_text(encoding="utf-8"))
    if not cases:
        raise SystemExit("eval/retrieval_set.json is empty: build it with eval.build_set")
    cfg = load_config()
    store = KnowledgeStore(GeminiEmbedder(cfg.embed_model, cfg.embed_dim),
                           cfg.collection, cfg.chroma_path)
    report = evaluate(store, cases, args.k)
    print_report(report, cfg.max_distance)
    report["calibration"] = calibrate(report["rows"])
    RESULT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
