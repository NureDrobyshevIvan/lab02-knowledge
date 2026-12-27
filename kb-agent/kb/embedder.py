"""Моделі ембедингів: Gemini для роботи, HashEmbedder для тестів без мережі."""

import hashlib
import math
import re
import time
from typing import Protocol

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()


class Embedder(Protocol):
    name: str
    calls: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class GeminiEmbedder:
    def __init__(self, model: str = "gemini-embedding-001", dim: int = 768,
                 batch_size: int = 50, pause: float = 10.0):
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self.pause = pause
        self.name = f"{model}:{dim}"
        self.calls = 0
        self._client = None

    @property
    def client(self):
        # клієнт створюємо при першому виклику
        if self._client is None:
            self._client = genai.Client()
        return self._client

    def _request(self, batch: list[str], task: str):
        # до 4 спроб при 429 і 503
        for attempt in range(4):
            try:
                self.calls += 1
                return self.client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task, output_dimensionality=self.dim),
                )
            except errors.APIError as exc:
                if exc.code not in (429, 503) or attempt == 3:
                    raise
                time.sleep(self.pause * (attempt + 1))

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            response = self._request(texts[i:i + self.batch_size], task)
            vectors += [normalize(list(e.values)) for e in response.embeddings]
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashEmbedder:
    # Для тестів. Вектор з хешів триграм символів, тому схожість лише лексична.

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-trigram:{dim}"
        self.calls = 0

    def vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            padded = f"#{word}#"
            for i in range(len(padded) - 2):
                digest = hashlib.md5(padded[i:i + 3].encode()).digest()
                vec[int.from_bytes(digest[:4], "little") % self.dim] += 1.0
        return normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self.vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self.vector(text)
