"""Build and query a local, page-cited hybrid RAG index from PDF files.

Retrieval combines:
- Dense semantic search with Sentence Transformers + ChromaDB.
- Lexical BM25 search over the indexed chunks.
- Reciprocal Rank Fusion (RRF) to combine both rankings.

BM25 is implemented locally so no additional retrieval package is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF_DIR = PROJECT_ROOT / "data" / "raw" / "pdfs reports"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "pdf_index_cache"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "dubai_pdf_chunks"
_AREA_ORDINAL_PATTERN = re.compile(
    r"\s+(First|Second|Third|Fourth|Fifth|Sixth|Seventh|1|2|3|4|5|6|7)$",
    re.IGNORECASE,
)
_AREA_AL_PREFIX_PATTERN = re.compile(r"^Al\s+", re.IGNORECASE)

# RRF constant. A value of 60 is a commonly used default.
RRF_K = 60
# Retrieve a wider pool from each retriever before fusing rankings.
CANDIDATE_MULTIPLIER = 5


@dataclass(frozen=True)
class PdfPage:
    source: str
    page: int
    text: str


@dataclass(frozen=True)
class PdfChunk:
    chunk_id: str
    source: str
    page: int
    text: str


def extract_pdf_pages(pdf_dir: Path) -> list[PdfPage]:
    """Extract text from each PDF page without renumbering blank pages."""
    import pymupdf

    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"PDF directory does not exist: {pdf_dir}")

    pdf_paths = sorted(pdf_dir.glob("*.pdf"), key=lambda path: path.name.casefold())
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in: {pdf_dir}")

    pages: list[PdfPage] = []
    for pdf_path in pdf_paths:
        with pymupdf.open(pdf_path) as document:
            for page_number, page in enumerate(document, start=1):
                pages.append(
                    PdfPage(
                        source=pdf_path.name,
                        page=page_number,
                        text=page.get_text("text", sort=True).strip(),
                    )
                )
    return pages


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into overlapping character chunks, preferring word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size")

    normalized_text = re.sub(r"\s+", " ", text).strip()
    chunks: list[str] = []
    start = 0

    while start < len(normalized_text):
        end = min(start + chunk_size, len(normalized_text))
        if end < len(normalized_text):
            boundary = normalized_text.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary

        chunk = normalized_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(normalized_text):
            break
        next_start = max(end - overlap, start + 1)
        previous_boundary = normalized_text.rfind(" ", start, next_start)
        start = previous_boundary + 1 if previous_boundary >= 0 else next_start

    return chunks


def make_chunks(
    pages: Sequence[PdfPage], chunk_size: int = 1000, overlap: int = 150
) -> list[PdfChunk]:
    """Chunk each page separately so every chunk retains its original citation."""
    chunks: list[PdfChunk] = []
    for page in pages:
        for chunk_number, text in enumerate(
            chunk_text(page.text, chunk_size=chunk_size, overlap=overlap)
        ):
            digest = hashlib.sha256(
                f"{page.source}\0{page.page}\0{chunk_number}\0{text}".encode("utf-8")
            ).hexdigest()[:24]
            chunks.append(
                PdfChunk(
                    chunk_id=digest,
                    source=page.source,
                    page=page.page,
                    text=text,
                )
            )
    return chunks


def _embed(
    texts: Sequence[str], model_name: str, batch_size: int = 32
) -> list[list[float]]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    vectors = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=len(texts) > batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vectors.tolist()


def build_index(
    pdf_dir: Path = DEFAULT_PDF_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    model_name: str = DEFAULT_MODEL,
    chunk_size: int = 1000,
    overlap: int = 150,
    batch_size: int = 32,
) -> int:
    """Extract, chunk, embed, and persist the PDFs in a local Chroma collection."""
    import chromadb

    pages = extract_pdf_pages(pdf_dir)
    chunks = make_chunks(pages, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError(
            f"No extractable text found in PDFs under {pdf_dir}. "
            "Scanned PDFs need OCR before indexing."
        )

    embeddings = _embed([chunk.text for chunk in chunks], model_name, batch_size)
    index_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(index_dir))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Remove this pipeline's prior documents so rebuilding cannot return stale chunks.
    collection.delete(where={"pipeline": "pdf_rag_v1"})
    batch_limit = 256
    for offset in range(0, len(chunks), batch_limit):
        batch = chunks[offset : offset + batch_limit]
        collection.add(
            ids=[chunk.chunk_id for chunk in batch],
            documents=[chunk.text for chunk in batch],
            metadatas=[
                {
                    "source": chunk.source,
                    "page": chunk.page,
                    "pipeline": "pdf_rag_v1",
                    "model": model_name,
                }
                for chunk in batch
            ],
            embeddings=embeddings[offset : offset + batch_limit],
        )

    manifest = {
        "embedding_model": model_name,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "document_count": len({page.source for page in pages}),
        "page_count": len(pages),
        "chunk_count": len(chunks),
    }
    (index_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return len(chunks)


def _tokenize(text: str) -> list[str]:
    """Tokenize words/numbers; punctuation and hyphens act as separators.

    For example, both 'Al Warsan' and 'Al-Warsan' become ['al', 'warsan'].
    """
    return re.findall(r"[a-z0-9]+", text.casefold())


def _contains_phrase(document: str, query_tokens: Sequence[str]) -> bool:
    """Check for a contiguous token phrase, ignoring punctuation differences."""
    if not query_tokens:
        return False
    document_tokens = _tokenize(document)
    width = len(query_tokens)
    return any(
        document_tokens[index : index + width] == list(query_tokens)
        for index in range(len(document_tokens) - width + 1)
    )


def build_area_name_mapping(
    area_names: Sequence[str],
) -> dict[str, dict[str, str | None]]:
    """Map official area names to a general name and optional ordinal."""
    area_mapping: dict[str, dict[str, str | None]] = {}
    for raw_area_name in area_names:
        if not isinstance(raw_area_name, str) or not raw_area_name.strip():
            raise ValueError("Area names must be non-empty strings.")
        area_name = " ".join(raw_area_name.split())
        ordinal_match = _AREA_ORDINAL_PATTERN.search(area_name)
        sub_district = ordinal_match.group(1) if ordinal_match else None
        name_without_ordinal = (
            _AREA_ORDINAL_PATTERN.sub("", area_name).strip()
            if ordinal_match
            else area_name
        )
        base_name = _AREA_AL_PREFIX_PATTERN.sub("", name_without_ordinal).strip()
        if not base_name:
            raise ValueError(f"Could not derive a general area name from {area_name!r}.")
        area_mapping[area_name] = {
            "base_name": base_name,
            "sub_district": sub_district,
        }
    return area_mapping


def search_area_with_fallback(
    area_name: str,
    area_mapping: dict[str, dict[str, str | None]],
    query_context: str,
    index_dir: Path = DEFAULT_INDEX_DIR,
    model_name: str = DEFAULT_MODEL,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Search the subdistrict phrase first, falling back to the general name if empty."""
    if area_name not in area_mapping:
        raise ValueError(f"No area-name mapping was provided for {area_name!r}.")

    parts = area_mapping[area_name]
    base_name = parts["base_name"]
    sub_district = parts["sub_district"]
    if not isinstance(base_name, str) or not base_name:
        raise ValueError(f"Invalid general area name for {area_name!r}.")

    specific_phrase = (
        f"{base_name} {sub_district}" if sub_district else base_name
    )
    specific_results = search_index(
        f"{specific_phrase} {query_context}",
        index_dir=index_dir,
        model_name=model_name,
        top_k=top_k,
        required_phrase=specific_phrase,
    )
    if specific_results or not sub_district:
        scope = "general_plus_subdistrict" if sub_district else "general_area"
        return [
            {
                **result,
                "matched_phrase": specific_phrase,
                "match_scope": scope,
            }
            for result in specific_results
        ]

    fallback_results = search_index(
        f"{base_name} {query_context}",
        index_dir=index_dir,
        model_name=model_name,
        top_k=top_k,
        required_phrase=base_name,
    )
    return [
        {
            **result,
            "matched_phrase": base_name,
            "match_scope": "general_area_fallback",
        }
        for result in fallback_results
    ]


def _bm25_scores(
    query_tokens: Sequence[str],
    documents: Sequence[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Calculate BM25 scores for all documents without an external dependency."""
    tokenized_documents = [_tokenize(document) for document in documents]
    document_count = len(tokenized_documents)
    if document_count == 0 or not query_tokens:
        return [0.0] * document_count

    lengths = [len(tokens) for tokens in tokenized_documents]
    average_length = sum(lengths) / document_count if document_count else 0.0
    if average_length == 0:
        return [0.0] * document_count

    document_frequencies: Counter[str] = Counter()
    term_frequencies: list[Counter[str]] = []
    for tokens in tokenized_documents:
        frequencies = Counter(tokens)
        term_frequencies.append(frequencies)
        document_frequencies.update(frequencies.keys())

    # Repeated query terms should not artificially multiply their contribution.
    unique_query_tokens = list(dict.fromkeys(query_tokens))
    scores: list[float] = []

    for frequencies, document_length in zip(term_frequencies, lengths):
        score = 0.0
        length_norm = k1 * (1 - b + b * document_length / average_length)
        for token in unique_query_tokens:
            frequency = frequencies.get(token, 0)
            if frequency == 0:
                continue

            df = document_frequencies[token]
            inverse_document_frequency = math.log(
                1 + (document_count - df + 0.5) / (df + 0.5)
            )
            denominator = frequency + length_norm
            score += inverse_document_frequency * (
                frequency * (k1 + 1) / denominator
            )
        scores.append(score)

    return scores


def search_index(
    query: str,
    index_dir: Path = DEFAULT_INDEX_DIR,
    model_name: str = DEFAULT_MODEL,
    top_k: int = 5,
    required_phrase: str | None = None,
) -> list[dict[str, Any]]:
    """Search with dense semantic retrieval + BM25, fused using RRF.

    `required_phrase`, when supplied, retains the original strict-filter behavior:
    only chunks containing that phrase are considered, then those candidates are
    ranked semantically.
    """
    import chromadb

    if not query.strip():
        raise ValueError("query must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if required_phrase is not None and not required_phrase.strip():
        raise ValueError("required_phrase must not be empty")

    manifest_path = index_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Index manifest not found at {manifest_path}; build the index first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    indexed_model = manifest["embedding_model"]
    if model_name != indexed_model:
        raise ValueError(
            f"Index uses embedding model {indexed_model!r}, but search requested "
            f"{model_name!r}. Search with the same model used to build the index."
        )

    client = chromadb.PersistentClient(path=str(index_dir))
    collection = client.get_collection(name=COLLECTION_NAME)
    count = collection.count()
    if count == 0:
        raise ValueError("The PDF index is empty; build the index before searching.")

    query_tokens = _tokenize(query)
    if not query_tokens:
        raise ValueError("Query must contain at least one searchable letter or number.")

    # Preserve the original exact-filter mode for callers that explicitly request it.
    if required_phrase is not None:
        indexed = collection.get(
            include=["documents", "metadatas", "embeddings"]
        )
        phrase_tokens = _tokenize(required_phrase)
        candidates = [
            (document, metadata, embedding)
            for document, metadata, embedding in zip(
                indexed["documents"], indexed["metadatas"], indexed["embeddings"]
            )
            if _contains_phrase(document, phrase_tokens)
        ]
        if not candidates:
            return []

        query_embedding = _embed([query], model_name)[0]
        ranked_candidates = []
        for document, metadata, embedding in candidates:
            similarity = sum(
                query_value * document_value
                for query_value, document_value in zip(query_embedding, embedding)
            )
            ranked_candidates.append((1.0 - similarity, document, metadata))
        ranked_candidates.sort(key=lambda result: result[0])

        return [
            {
                "source": metadata["source"],
                "page": metadata["page"],
                "text": document,
                "cosine_distance": distance,
            }
            for distance, document, metadata in ranked_candidates[:top_k]
        ]

    # Load indexed text once per search for BM25. This also lets keyword search
    # find exact proper nouns even when the embedding model does not understand them.
    indexed = collection.get(include=["documents", "metadatas"])
    all_documents = indexed["documents"]
    all_metadatas = indexed["metadatas"]
    all_ids = indexed["ids"]

    candidate_k = min(max(top_k * CANDIDATE_MULTIPLIER, top_k), count)

    # 1) Dense semantic candidates.
    semantic_results = collection.query(
        query_embeddings=_embed([query], model_name),
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    semantic_ids = semantic_results["ids"][0]
    semantic_distances = semantic_results["distances"][0]
    semantic_rank = {
        chunk_id: rank
        for rank, chunk_id in enumerate(semantic_ids, start=1)
    }
    semantic_distance_by_id = dict(zip(semantic_ids, semantic_distances))

    # 2) Lexical BM25 candidates across the entire corpus.
    bm25_values = _bm25_scores(query_tokens, all_documents)
    bm25_ranked_indices = sorted(
        range(len(bm25_values)),
        key=lambda index: bm25_values[index],
        reverse=True,
    )
    positive_bm25_indices = [
        index for index in bm25_ranked_indices if bm25_values[index] > 0
    ][:candidate_k]

    bm25_rank = {
        all_ids[index]: rank
        for rank, index in enumerate(positive_bm25_indices, start=1)
    }
    bm25_score_by_id = {
        all_ids[index]: bm25_values[index] for index in positive_bm25_indices
    }

    # 3) Reciprocal Rank Fusion. A small phrase bonus prioritizes chunks that
    # contain the complete query phrase (e.g. "Al Warsan"), not just one token.
    id_to_record = {
        chunk_id: (document, metadata)
        for chunk_id, document, metadata in zip(
            all_ids, all_documents, all_metadatas
        )
    }
    candidate_ids = set(semantic_rank) | set(bm25_rank)
    fused_results = []

    for chunk_id in candidate_ids:
        score = 0.0
        if chunk_id in semantic_rank:
            score += 1.0 / (RRF_K + semantic_rank[chunk_id])
        if chunk_id in bm25_rank:
            score += 1.0 / (RRF_K + bm25_rank[chunk_id])

        document, metadata = id_to_record[chunk_id]
        exact_phrase_match = _contains_phrase(document, query_tokens)
        if exact_phrase_match:
            score += 0.01

        fused_results.append(
            {
                "source": metadata["source"],
                "page": metadata["page"],
                "text": document,
                "cosine_distance": semantic_distance_by_id.get(chunk_id),
                "bm25_score": bm25_score_by_id.get(chunk_id, 0.0),
                "rrf_score": score,
                "exact_phrase_match": exact_phrase_match,
            }
        )

    fused_results.sort(
        key=lambda result: (
            result["rrf_score"],
            result["bm25_score"],
        ),
        reverse=True,
    )
    return fused_results[:top_k]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="Build or refresh the local PDF index")
    build.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    build.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    build.add_argument("--model", default=DEFAULT_MODEL)
    build.add_argument("--chunk-size", type=int, default=1000)
    build.add_argument("--overlap", type=int, default=150)
    build.add_argument("--batch-size", type=int, default=32)

    search = commands.add_parser("search", help="Search indexed PDF chunks")
    search.add_argument("query")
    search.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    search.add_argument("--model", default=DEFAULT_MODEL)
    search.add_argument("--top-k", type=int, default=5)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "build":
        chunk_count = build_index(
            pdf_dir=args.pdf_dir,
            index_dir=args.index_dir,
            model_name=args.model,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            batch_size=args.batch_size,
        )
        print(f"Indexed {chunk_count} chunks at {args.index_dir}")
        return

    results = search_index(
        args.query,
        index_dir=args.index_dir,
        model_name=args.model,
        top_k=args.top_k,
    )
    for result in results:
        print(f"\n[{result['source']} p. {result['page']}]")
        if result["cosine_distance"] is not None:
            print(f"Cosine distance: {result['cosine_distance']:.4f}")
        print(f"BM25 score: {result['bm25_score']:.4f}")
        print(f"RRF score: {result['rrf_score']:.4f}")
        if result["exact_phrase_match"]:
            print("Exact phrase match: yes")
        print(result["text"])


if __name__ == "__main__":
    main()
