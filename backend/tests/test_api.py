import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main, rag
from app.config import settings


class FakeCollection:
    """In-memory stand-in for ChromaDB collection during unit tests."""

    def __init__(self) -> None:
        self.items: list[dict] = []

    def count(self) -> int:
        return len(self.items)

    def add(self, ids, documents, metadatas, embeddings) -> None:
        for item_id, doc, meta, emb in zip(ids, documents, metadatas, embeddings):
            self.items.append(
                {"id": item_id, "document": doc, "metadata": meta, "embedding": emb}
            )

    def query(self, query_embeddings, n_results, include):
        hits = self.items[:n_results]
        return {
            "documents": [[item["document"] for item in hits]],
            "metadatas": [[item["metadata"] for item in hits]],
        }


class FakeAsyncModels:
    """Mocked Gemini async models client."""

    async def embed_content(self, model, contents, config=None):
        texts = contents if isinstance(contents, list) else [contents]
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3]) for _ in texts]
        )

    async def generate_content_stream(self, model, contents):
        async def _stream():
            yield SimpleNamespace(text="The invoice total is ")
            yield SimpleNamespace(text="$1,250.00.")

        return _stream()


@pytest.fixture
def client(monkeypatch):
    fake_collection = FakeCollection()
    fake_gemini = SimpleNamespace(aio=SimpleNamespace(models=FakeAsyncModels()))

    monkeypatch.setattr(settings, "api_key", "test-secret")
    monkeypatch.setattr(settings, "gemini_api_key", "fake-gemini-key")
    monkeypatch.setattr(settings, "max_upload_bytes", 1024 * 1024)
    monkeypatch.setattr(rag, "_collection", lambda: fake_collection)
    monkeypatch.setattr(rag, "_client", lambda: fake_gemini)

    return TestClient(main.app)


def _parse_sse(body: str) -> list[dict]:
    events = []
    for line in body.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line.removeprefix("data: ")))
    return events


def test_health(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_protected_routes_require_api_key(client: TestClient):
    assert client.post("/chat", json={"question": "Total?"}).status_code == 401
    assert (
        client.post(
            "/chat",
            headers={"X-API-Key": "wrong"},
            json={"question": "Total?"},
        ).status_code
        == 401
    )
    assert client.post("/upload").status_code == 401


def test_upload_rejects_non_pdf_and_bad_header(client: TestClient):
    headers = {"X-API-Key": "test-secret"}

    res = client.post(
        "/upload",
        headers=headers,
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert res.status_code == 415

    res = client.post(
        "/upload",
        headers=headers,
        files={"file": ("fake.pdf", b"not-a-pdf", "application/pdf")},
    )
    assert res.status_code == 400


def test_upload_rejects_oversized_pdf(client: TestClient, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_bytes", 10)
    res = client.post(
        "/upload",
        headers={"X-API-Key": "test-secret"},
        files={"file": ("big.pdf", b"%PDF-1.4-too-long", "application/pdf")},
    )
    assert res.status_code == 413


def test_upload_and_chat_stream_with_citations(client: TestClient, monkeypatch):
    headers = {"X-API-Key": "test-secret"}
    monkeypatch.setattr(
        rag,
        "_extract_pdf_pages",
        lambda data: [(1, "Invoice #42 total due is $1,250.00.")],
    )

    upload_res = client.post(
        "/upload",
        headers=headers,
        files={"file": ("invoice.pdf", b"%PDF-1.4 dummy", "application/pdf")},
    )
    assert upload_res.status_code == 200
    assert upload_res.json() == {"filename": "invoice.pdf", "chunks": 1}

    chat_res = client.post(
        "/chat",
        headers=headers,
        json={"question": "What is the invoice total?"},
    )
    assert chat_res.status_code == 200

    events = _parse_sse(chat_res.text)
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    sources = [e["sources"] for e in events if e["type"] == "sources"]

    assert tokens == "The invoice total is $1,250.00."
    assert sources == [[{"filename": "invoice.pdf", "page": 1}]]


def test_chat_returns_fallback_when_no_documents(client: TestClient):
    res = client.post(
        "/chat",
        headers={"X-API-Key": "test-secret"},
        json={"question": "What is the revenue?"},
    )
    assert res.status_code == 200
    events = _parse_sse(res.text)
    assert events == [
        {"type": "token", "text": "I don't know."},
        {"type": "sources", "sources": []},
    ]


def test_split_text_chunks_with_overlap():
    text = " ".join(f"word{i}" for i in range(600))
    chunks = rag._split_text(text)
    assert len(chunks) >= 2
    assert all(len(c) <= rag.CHUNK_SIZE for c in chunks)
