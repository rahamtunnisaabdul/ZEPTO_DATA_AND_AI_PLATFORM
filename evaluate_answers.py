
import json
from fastapi.testclient import TestClient
from main import app

# Load the evaluation questions
with open("evaluation_questions.json", "r", encoding="utf-8") as file:
    questions = json.load(file)

client = TestClient(app)

results = []

print("\nStarting API answer evaluation...\n")

for item in questions:
    response = client.post(
        "/ask",
        json={"query": item["question"]}
    )

    if response.status_code == 200:
        data = response.json()

        result = {
            "id": item["id"],
            "question": item["question"],
            "expected_source": item["expected_source"],
            "answer": data["answer"],
            "sources": data["sources"],
            "confidence": data["confidence"],
            "status_code": response.status_code
        }
    else:
        result = {
            "id": item["id"],
            "question": item["question"],
            "expected_source": item["expected_source"],
            "status_code": response.status_code,
            "error": response.text
        }

    results.append(result)

    print(f"Question {item['id']}: {item['question']}")
    print("Answer:", result.get("answer", result.get("error")))
    print("Sources:", result.get("sources", []))
    print("-" * 60)

with open("answer_evaluation_results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

successful = sum(
    result["status_code"] == 200 for result in results
)

print("\n========== API EVALUATION SUMMARY ==========")
print(f"Total questions: {len(questions)}")
print(f"Successful API responses: {successful}")
print(f"Failed API responses: {len(questions) - successful}")
print("Detailed results saved to answer_evaluation_results.json")
