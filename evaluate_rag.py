
import json
import time

import chromadb
from sentence_transformers import SentenceTransformer


# Load evaluation questions
with open("evaluation_questions.json", "r", encoding="utf-8") as file:
    questions = json.load(file)

# Load embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to existing ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="zepto_policies")

hits = 0
total_time = 0
results = []

print("\nStarting RAG retrieval evaluation...\n")

for item in questions:
    question = item["question"]
    expected_source = item["expected_source"]

    start_time = time.perf_counter()

    query_embedding = model.encode(question).tolist()

    retrieved = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["metadatas", "distances"]
    )

    elapsed = time.perf_counter() - start_time
    total_time += elapsed

    retrieved_sources = [
        metadata["source_file"]
        for metadata in retrieved["metadatas"][0]
    ]

    hit = expected_source in retrieved_sources

    if hit:
        hits += 1

    results.append({
        "question": question,
        "expected_source": expected_source,
        "retrieved_sources": retrieved_sources,
        "hit": hit,
        "retrieval_time_ms": round(elapsed * 1000, 2)
    })

    status = "HIT" if hit else "MISS"
    print(f"{status}: {question}")
    print(f"Expected: {expected_source}")
    print(f"Retrieved: {retrieved_sources}\n")

# Calculate metrics
hit_rate = (hits / len(questions)) * 100
average_latency = (total_time / len(questions)) * 1000

print("=" * 50)
print("RAG EVALUATION RESULTS")
print("=" * 50)
print(f"Total questions: {len(questions)}")
print(f"Correct retrievals: {hits}")
print(f"Hit Rate@3: {hit_rate:.2f}%")
print(f"Average retrieval latency: {average_latency:.2f} ms")

# Save detailed results
with open("evaluation_results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\nDetailed results saved to evaluation_results.json")
