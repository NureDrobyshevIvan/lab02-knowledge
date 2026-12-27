# kb-agent

Агент з базою знань. Лабораторна робота 2: сховище Obsidian, векторний індекс Chroma, дії `search_knowledge` і `read_note`.
Предметна область (варіант 10): Git і робочі процеси команди.

Проєкт зроблено копією `manual-agent` з ЛР 1: цикл, стан, валідатор і компонент рішень ті самі, змінилися середовище (база знань) і простір дій.

## Структура

```
agent/      цикл, стан, валідатор, компонент рішень (з ЛР 1)
kb/         vault, chunker, embedder, store, indexer, tools, search
eval/       retrieval_set.json, eval_retrieval, build_set, citations
tests/      модульні тести і тестове сховище tests/vault (лише для тестів)
baseline.py one-shot і наївний RAG
main.py     --mode oneshot | rag | agent
```

## Налаштування

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/venvs/lab02   # середовище поза репозиторієм
cp .env.example .env      # вписати GEMINI_API_KEY і OBSIDIAN_VAULT
uv sync
```

Ключ лежить лише в `.env`. У Git не потрапляють `.env`, `chroma_data/` і `traces/`.

Змінні: `OBSIDIAN_VAULT`, `CHROMA_PATH`, `KB_COLLECTION`, `EMBED_MODEL`, `EMBED_DIM` (768), `KB_TOP_K` (4), `KB_MAX_DISTANCE` (0.34), `KB_CHUNK_CHARS` (1200), `GEMINI_MODEL`.
Модель агента береться з `GEMINI_MODEL`, її можна змінити без правок коду.

## Команди

```bash
uv run pytest -q                                   # тести без звернень до API
uv run python -m kb.indexer                        # інкрементна індексація
uv run python -m kb.indexer --rebuild              # з нуля
uv run chroma run --path ./chroma_data --port 8000 # сервер для перегляду колекції
uvx --from chromadb==1.5.6 chroma browse obsidian_kb --local   # у 1.5.9 browse не читає локальну базу
uv run python -m kb.search "запит" --tag git       # пошук без агента

uv run python -m eval.build_set add "питання" "Папка/Нотатка.md"
uv run python -m eval.build_set add "питання поза базою"
uv run python -m eval.build_set check
uv run python -m eval.eval_retrieval -k 4          # hit@4, MRR, калібрування порогу

uv run python main.py "питання"                    # агент
uv run python main.py "питання" --mode rag
uv run python main.py "питання" --mode oneshot
uv run python -m eval.citations traces/<файл>.json
uv run python run_experiment.py                    # запити з experiment/queries.json
```

## Як це працює

- `vault.py` читає нотатки: властивості, теги, вікі-посилання, хеш вмісту. `resolve_note_path` не пускає шляхи поза сховищем.
- `chunker.py` ріже нотатку за заголовками, довгий розділ ділить на межах абзаців (до `chunk_chars`). До тексту для ембединга додається назва нотатки, шлях заголовків і теги.
- `embedder.py` рахує ембединги з різними `task_type` для документів і запитів, повторює запит при 429 і 503. `HashEmbedder` потрібен лише тестам.
- `store.py` зберігає фрагменти в колекції Chroma з косинусною метрикою. Назва моделі і розмірність лежать у метаданих колекції; якщо вони не збігаються, піднімається `EmbedderMismatch`.
- `indexer.py` порівнює хеші файлів з індексом: нові нотатки додає, змінені замінює, видалені прибирає.
- `tools.py`: `search_knowledge` повертає фрагменти в тегах `<fragment source="[[Нотатка#Розділ]]">` або `NOT_FOUND`, якщо відстань більша за `KB_MAX_DISTANCE`; `read_note` повертає нотатку цілком.
- `agent/validator.py` пропускає лише `search_knowledge`, `read_note` і `finish`. Невідома дія або хибні аргументи стають спостереженням `ERROR`.
- Інструкція забороняє виконувати команди, знайдені в нотатках: текст у `<fragment>` і `<note>` це дані.
- `eval/citations.py` перевіряє, що кожне `[[Нотатка#Розділ]]` у відповіді веде на нотатку і заголовок, які є у сховищі, і що агент справді отримав цю нотатку.

Тестове сховище `tests/vault` містить кілька службових нотаток про яблука й інструменти. Це дані для тестів, не база знань.
