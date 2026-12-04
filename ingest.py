from pathlib import Path
import re

import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "zepto_policies"
MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


# ============================================================
# INITIALIZE MODEL AND CHROMADB
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(MODEL_NAME)

chroma_client = chromadb.PersistentClient(
    path=str(DB_DIR)
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


# ============================================================
# DOCUMENT CHUNKING
# ============================================================


def split_into_chunks(text):
    """Create overlapping chunks while preferring sentence boundaries."""

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks = []
    current_chunk = ""

    def get_overlap(chunk):
        words = chunk.split()
        overlap_words = []
        overlap_length = 0

        for word in reversed(words):
            extra_length = len(word) + (1 if overlap_words else 0)

            if overlap_length + extra_length > CHUNK_OVERLAP:
                break

            overlap_words.insert(0, word)
            overlap_length += extra_length

        return " ".join(overlap_words)

    for sentence in sentences:

        # Handle an unusually long sentence by splitting it at word boundaries.
        if len(sentence) > CHUNK_SIZE:

            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = get_overlap(current_chunk)

            for word in sentence.split():

                candidate = f"{current_chunk} {word}".strip()

                if len(candidate) > CHUNK_SIZE and current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = get_overlap(current_chunk)
                    candidate = f"{current_chunk} {word}".strip()

                current_chunk = candidate

            continue

        candidate = f"{current_chunk} {sentence}".strip()

        if len(candidate) > CHUNK_SIZE and current_chunk:

            chunks.append(current_chunk)

            current_chunk = get_overlap(current_chunk)

            candidate = f"{current_chunk} {sentence}".strip()

            if len(candidate) > CHUNK_SIZE:
                current_chunk = sentence
            else:
                current_chunk = candidate

        else:
            current_chunk = candidate

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# ============================================================
# LOAD DOCUMENTS
# ============================================================

def load_documents():

    documents = []
    ids = []
    metadatas = []

    files = sorted(DOCS_DIR.glob("doc_*.txt"))

    if len(files) != 8:
        raise ValueError(
            f"Expected 8 policy documents, found {len(files)}."
        )

    for file_path in files:

        text = file_path.read_text(encoding="cp1252").strip()

        chunks = split_into_chunks(text)

        for index, chunk in enumerate(chunks):

            chunk_id = f"{file_path.stem}_chunk_{index + 1:03d}"

            documents.append(chunk)
            ids.append(chunk_id)

            metadatas.append({
                "source_file": file_path.name,
                "chunk_index": index + 1
            })

    return documents, ids, metadatas


# ============================================================
# GENERATE EMBEDDINGS AND STORE IN CHROMADB
# ============================================================

def ingest_documents():

    documents, ids, metadatas = load_documents()

    print(f"Loaded {len(ids)} document chunks.")

    embeddings = embedding_model.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=True
    ).tolist()

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("\nIngestion completed successfully!")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Total chunks stored: {collection.count()}")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    ingest_documents()
