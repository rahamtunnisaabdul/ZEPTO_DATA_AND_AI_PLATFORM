
import json
import re
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = BASE_DIR / "evaluation_questions.json"
DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "chroma_db"

MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "zepto_policies"
TOP_K = 3


def load_questions():
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def load_policy_documents():
    documents = []

    for path in sorted(DOCS_DIR.glob("*.txt")):
        text = path.read_text(encoding="cp1252")
        documents.append({
            "source": path.name,
            "text": text
        })

    return documents


def keyword_baseline(question, documents):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        stop_words="english"
    )

    corpus = [doc["text"] for doc in documents]
    matrix = vectorizer.fit_transform(corpus)

    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix).flatten()

    ranked_indices = scores.argsort()[::-1][:TOP_K]

    return [
        documents[index]["source"]
        for index in ranked_indices
    ]


def vector_search(question, model, collection):
    start = time.perf_counter()

    query_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K
    )

    latency_ms = (time.perf_counter() - start) * 1000

    sources = results["metadatas"][0]

    ranked_sources = [
        metadata["source_file"]
        for metadata in sources
    ]

    return ranked_sources, latency_ms


def evaluate():
    questions = load_questions()
    documents = load_policy_documents()

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(COLLECTION_NAME)

    vector_hits = 0
    keyword_hits = 0

    vector_latency = []
    results = []

    for item in questions:
        question = item["question"]
        expected_source = item["expected_source"]

        vector_sources, latency = vector_search(
            question, model, collection
        )

        keyword_sources = keyword_baseline(
            question, documents
        )

        vector_hit = expected_source in vector_sources
        keyword_hit = expected_source in keyword_sources

        vector_hits += int(vector_hit)
        keyword_hits += int(keyword_hit)
        vector_latency.append(latency)

        results.append({
            "question": question,
            "expected_source": expected_source,
            "vector_top3": vector_sources,
            "keyword_top3": keyword_sources,
            "vector_hit": vector_hit,
            "keyword_hit": keyword_hit,
            "vector_latency_ms": round(latency, 2)
        })

    total = len(questions)

    report = {
        "total_questions": total,
        "top_k": TOP_K,
        "vector_search": {
            "hits": vector_hits,
            "hit_rate_at_3": round(vector_hits / total * 100, 2),
            "average_latency_ms": round(
                sum(vector_latency) / len(vector_latency), 2
            )
        },
        "keyword_baseline": {
            "hits": keyword_hits,
            "hit_rate_at_3": round(keyword_hits / total * 100, 2)
        },
        "question_results": results
    }

    output_file = BASE_DIR / "benchmark_results.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== RETRIEVAL BENCHMARK ==========")
    print(f"Total questions: {total}")

    print("\nVector Search:")
    print(f"Hit Rate@3: {report['vector_search']['hit_rate_at_3']}%")
    print(
        "Average retrieval latency: "
        f"{report['vector_search']['average_latency_ms']} ms"
    )

    print("\nKeyword Baseline:")
    print(f"Hit Rate@3: {report['keyword_baseline']['hit_rate_at_3']}%")

    print(f"\nDetailed results saved to: {output_file}")


if __name__ == "__main__":
    evaluate()
