"""Перевірка посилань [[Нотатка#Розділ]] у відповіді.

Посилання дійсне, якщо нотатка існує у сховищі, розділ є серед її заголовків
і джерело справді було отримано агентом у спостереженнях.

Запуск: uv run python -m eval.citations traces/trace_....json
"""

import json
import sys
from pathlib import Path

from kb.chunker import list_headings
from kb.vault import WIKILINK, iter_notes

SOURCE_ATTR = 'source="[['


def vault_index(vault: Path) -> dict[str, set[str]]:
    # {назва, ім'я файлу або аліас нотатки (малими): її заголовки}
    index: dict[str, set[str]] = {}
    for note in iter_notes(vault):
        heads = {h.lower() for h in list_headings(note.body)}
        names = {note.title, Path(note.path).stem, *note.aliases}
        for name in names:
            index.setdefault(name.lower(), set()).update(heads)
    return index


def received_sources(observations: list[str]) -> set[str]:
    found = set()
    for obs in observations:
        for m in WIKILINK.finditer("".join(
                line for line in (obs or "").splitlines() if SOURCE_ATTR in line)):
            found.add(m.group(1).strip().lower())
    return found


def check_citations(answer: str, observations: list[str], vault: Path) -> dict:
    index = vault_index(vault)
    received = received_sources(observations)
    cited = [(m.group(1).strip(), (m.group(2) or "").strip())
             for m in WIKILINK.finditer(answer or "")]
    valid = []
    invalid = []
    for name, section in cited:
        label = f"{name}#{section}" if section else name
        heads = index.get(name.lower())
        ok = heads is not None and (not section or section.lower() in heads)
        ok = ok and name.lower() in received
        (valid if ok else invalid).append(label)
    return {"cited": len(cited), "valid": len(valid),
            "invalid": sorted(set(invalid)),
            "grounded": bool(cited) and not invalid}


def main() -> None:
    from kb.config import load_config

    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    observations = [r["observation"] for r in data["trace"] if r["observation"]]
    result = check_citations(data["final_answer"], observations, load_config().vault_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
