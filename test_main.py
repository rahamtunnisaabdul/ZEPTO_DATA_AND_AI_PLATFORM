
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_policy_question():
    response = client.post(
        "/ask",
        json={"query": "How long does Zepto delivery take?"}
    )

    assert response.status_code == 200

    data = response.json()
    assert isinstance(data["answer"], str)
    assert len(data["answer"]) > 0
    assert isinstance(data["sources"], list)
    assert len(data["sources"]) > 0
    assert 0 <= data["confidence"] <= 1


def test_general_question():
    response = client.post(
        "/ask",
        json={"query": "Who is the President of India?"}
    )

    assert response.status_code == 200

    data = response.json()
    assert data["answer"] == (
        "I can only answer questions about Zepto policies right now."
    )
    assert data["sources"] == []
    assert 0 <= data["confidence"] <= 1


def test_empty_query():
    response = client.post(
        "/ask",
        json={"query": ""}
    )

    assert response.status_code == 422


def test_missing_query():
    response = client.post("/ask", json={})

    assert response.status_code == 422


def test_response_schema():
    response = client.post(
        "/ask",
        json={"query": "How long is a Zepto gift card valid?"}
    )

    assert response.status_code == 200

    data = response.json()
    assert set(data.keys()) == {
        "answer", "sources", "confidence"
    }
    assert isinstance(data["answer"], str)
    assert isinstance(data["sources"], list)
    assert isinstance(data["confidence"], (int, float))
