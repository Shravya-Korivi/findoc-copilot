import asyncio
import logging
import uuid
from io import BytesIO
from pathlib import PurePosixPath
from typing import Any

import chromadb
from google import genai
from google.genai import types
from pypdf import PdfReader

from app.config import settings

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
)
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200
EMBEDDING_BATCH_SIZE = 100
TOP_K = 4

_chroma_client: chromadb.ClientAPI | None = None
_collection_instance: chromadb.Collection | None = None
_gemini_client: genai.Client | None = None


def _collection() -> chromadb.Collection:
    """Lazily initialize the persistent Chroma collection."""
    global _chroma_client, _collection_instance
    if _collection_instance is None:
        _chroma_client = chromadb.PersistentClient(path=settings.chroma_path)
        _collection_instance = _chroma_client.get_or_create_collection(
            name="document_chunks",
            metadata={"hnsw:space": "cosine"},
        )
    return _collection_instance


def _client() -> genai.Client:
    """Lazily initialize the Gemini API client."""
    global _gemini_client
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is not configured")
    if _gemini_client is None:
        _gemini_client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=2)
            ),
        )
    return _gemini_client


def _split_text(text: str) -> list[str]:
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


def _extract_pdf_pages(data: bytes) -> list[tuple[int, str]]:
    reader = PdfReader(BytesIO(data))
    return [
        (page_number, page.extract_text() or "")
        for page_number, page in enumerate(reader.pages, start=1)
    ]


async def _embed_documents(chunks: list[str]) -> list[list[float]]:
    embeddings = []
    try:
        for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            response = await _client().aio.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=chunks[start : start + EMBEDDING_BATCH_SIZE],
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            embeddings.extend(
                embedding.values for embedding in response.embeddings
            )
    except Exception as exc:
        logger.exception("Gemini document embedding failed")
        raise RuntimeError("Document embedding failed") from exc
    return embeddings


async def ingest_pdf(data: bytes, filename: str) -> int:
    try:
        pages = await asyncio.to_thread(_extract_pdf_pages, data)
    except Exception as exc:
        logger.info("Could not parse uploaded PDF %s", filename, exc_info=True)
        raise ValueError("Could not read this PDF") from exc

    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for page_number, page_text in pages:
        for chunk in _split_text(page_text):
            documents.append(chunk)
            metadatas.append({"filename": filename, "page": page_number})
    if not documents:
        raise ValueError("The PDF contains no extractable text")

    embeddings = await _embed_documents(documents)
    col = _collection()
    await asyncio.to_thread(
        col.add,
        ids=[str(uuid.uuid4()) for _ in documents],
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    return len(documents)


async def retrieve(question: str) -> tuple[list[str], list[dict[str, Any]]]:
    col = _collection()
    count = await asyncio.to_thread(col.count)
    if not count:
        return [], []

    try:
        response = await _client().aio.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=question,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        query_embedding = response.embeddings[0].values
    except Exception as exc:
        logger.exception("Gemini query embedding failed")
        raise RuntimeError("Question embedding failed") from exc

    result = await asyncio.to_thread(
        col.query,
        query_embeddings=[query_embedding],
        n_results=min(TOP_K, count),
        include=["documents", "metadatas"],
    )
    documents = result["documents"][0] if result["documents"] else []
    metadatas = result["metadatas"][0] if result["metadatas"] else []
    citations = []
    seen = set()
    for metadata in metadatas:
        citation = {"filename": metadata["filename"], "page": metadata["page"]}
        key = (citation["filename"], citation["page"])
        if key not in seen:
            citations.append(citation)
            seen.add(key)
    return documents, citations


async def stream_answer(question: str, documents: list[str], citations: list[dict[str, Any]]):
    source_context = "\n\n".join(
        f"[Source {i + 1}]\n{document}" for i, document in enumerate(documents)
    )
    prompt = (
        "Answer the question using ONLY the document context below. "
        'If the answer is not present, say exactly "I don\'t know." '
        "Do not use outside knowledge.\n\n"
        f"Document context:\n{source_context}\n\nQuestion: {question}"
    )
    for model in GENERATION_MODELS:
        yielded = False
        try:
            stream = await _client().aio.models.generate_content_stream(
                model=model,
                contents=prompt,
            )
            async for response in stream:
                if response.text:
                    yielded = True
                    yield {"type": "token", "text": response.text}
            break
        except Exception:
            logger.warning("Gemini generation failed with model %s", model, exc_info=True)
            if yielded:
                yield {"type": "error", "message": "Answer generation interrupted"}
                break
    else:
        logger.error("All Gemini generation models failed")
        yield {"type": "error", "message": "Answer generation failed"}
    yield {"type": "sources", "sources": citations}


def safe_filename(filename: str) -> str:
    return PurePosixPath(filename.replace("\\", "/")).name
