import json

with open("answer_evaluation_results.json", "r", encoding="utf-8") as file:
    results = json.load(file)

for item in results:
    print(f"\nQ{item['id']}: {item['question']}")
    print(f"Answer: {item['answer']}")
    print(f"Sources: {item['sources']}")
    print("-" * 80)