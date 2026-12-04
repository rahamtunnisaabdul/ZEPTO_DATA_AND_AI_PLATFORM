import os
import logging
from typing import TypedDict

from project_config import (
    PROJECT_VERSION,
    EMBEDDING_MODEL,
    COLLECTION_NAME,
    POLICY_DATASET_VERSION,
    TOP_K
)
# ============================================================
# APPLICATION LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("support_assistant.log", encoding="utf-8")
    ]
)

logger = logging.getLogger(__name__)

logger.info(
    "Starting %s version %s",
    "Zepto Support Assistant",
    PROJECT_VERSION
)


from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sentence_transformers import SentenceTransformer
import chromadb

from langgraph.graph import StateGraph, START, END


# ============================================================
# MOCK LLM CONFIGURATION
# ============================================================

MOCK_LLM = os.getenv("MOCK_LLM", "1") != "0"

print(
    "Running in MOCK mode."
    if MOCK_LLM
    else "Running in REAL LLM mode."
)

# ============================================================
# STRUCTURED LLM PROMPT
# ============================================================

PROMPT_TEMPLATE = """
ROLE:
You are a helpful customer support assistant for Zepto.

CONTEXT:
Use only the Zepto policy information provided below.

TASK:
Answer the customer's question using the retrieved policy context.

FORMAT:
Return a valid JSON object with these fields:
- answer: A clear answer to the customer's question.
- sources: A list of document chunk IDs used.
- confidence: A number between 0 and 1.

LENGTH:
Keep the answer concise, ideally within 2-3 sentences.

CONSTRAINTS:
- Do not answer using information not present in the context.
- Do not invent or assume Zepto policies.
- If the context does not contain the answer, clearly say so.

FEW-SHOT EXAMPLE:

Context:
Standard delivery is free for orders above INR 149.
Orders below INR 149 incur a delivery fee of INR 25.

Question:
What is the delivery fee for orders below INR 149?

Expected JSON:
{
    "answer": "Orders below INR 149 incur a delivery fee of INR 25.",
    "sources": ["doc_01_chunk_001"],
    "confidence": 1.0
}

NOW ANSWER THE CUSTOMER'S QUESTION:

Context:
{context}

Question:
{question}
"""

# ============================================================
# 1. CONFIGURATION
# ============================================================

DOCS_PATH = "docs"

app = FastAPI(
    title="Zepto Support Assistant",
    version="1.0.0"
)


# ============================================================
# 2. LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

logger.info("Embedding model loaded: %s", EMBEDDING_MODEL)
logger.info("Policy dataset version: %s", POLICY_DATASET_VERSION)

print("Embedding model loaded.")


# ============================================================
# ============================================================
# 3. CONNECT TO EXISTING CHROMA DATABASE
# ============================================================

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print(
    f"Connected to ChromaDB. "
    f"Total chunks: {collection.count()}"
)

# ============================================================
# 6. LANGGRAPH STATE
# ============================================================

class SupportState(TypedDict):

    query: str
    intent: str
    answer: str
    sources: list
    confidence: float


# ============================================================
# 7. INTENT CLASSIFICATION
# ============================================================


def classify_intent(state: SupportState):

    query = state["query"].lower()

    policy_keywords = [
        # Required keywords
        "delivery",
        "return",
        "refund",
        "membership",
        "tracking",
        "cancel",
        "gift card",
        "support hours",

        # Additional policy-related keywords
        "zepto pass",
        "pass+",
        "basic membership",
        "priority",
        "order",
        "packed",
        "perishable",
        "non-perishable",
        "damaged",
        "missing",
        "incorrect item",
        "replacement",
        "gift cards",
        "pincode",
        "eta",
        "estimated delivery",
        "live map",
        "live location",
        "support",
        "customer service",
        "chat",
        "email",
        "phone",
        "denomination",
        "billing period",
        "pickup",
        "payment method"
    ]

    is_policy_question = any(
        keyword in query
        for keyword in policy_keywords
    )

    if is_policy_question:
        intent = "policy_question"
    else:
        intent = "general_question"

    return {
        "intent": intent
    }


# ============================================================
# 8. RETRIEVE POLICY INFORMATION
# ============================================================

# ============================================================
# 8. RETRIEVE POLICY INFORMATION
# ============================================================


def retrieve_and_answer(state: SupportState):

    query = state["query"].lower()

    # Convert the user's question into an embedding
    query_embedding = embedding_model.encode(
        [query]
    ).tolist()

    # Retrieve the top 3 most relevant chunks
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_documents = results["documents"][0]
    retrieved_ids = results["ids"][0]
    retrieved_metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    # Identify the most relevant policy document
    preferred_source = None

    if any(word in query for word in [
        "membership", "zepto pass", "pass+", "billing period"
    ]):
        preferred_source = "doc_03.txt"

    elif any(word in query for word in [
        "gift card", "gift cards"
    ]):
        preferred_source = "doc_07.txt"

    elif any(word in query for word in [
        "damaged", "missing", "incorrect", "replacement"
    ]):
        preferred_source = "doc_06.txt"

    elif any(word in query for word in [
        "tracking", "eta", "live location", "live map"
    ]):
        preferred_source = "doc_04.txt"

    elif any(word in query for word in [
        "support", "customer service", "chat",
        "email", "phone", "support hours"
    ]):
        preferred_source = "doc_08.txt"

    elif any(word in query for word in [
        "cancel", "cancellation", "packed"
    ]):
        preferred_source = "doc_05.txt"

    elif any(word in query for word in [
        "return", "refund", "perishable", "non-perishable"
    ]):
        preferred_source = "doc_02.txt"

    elif any(word in query for word in [
        "delivery", "priority", "pincode"
    ]):
        preferred_source = "doc_01.txt"

    # Rerank retrieved chunks using policy document metadata
    if preferred_source:
        ranked_indices = sorted(
            range(len(retrieved_documents)),
            key=lambda i: (
                retrieved_metadatas[i]["source_file"] != preferred_source,
                distances[i]
            )
        )
    else:
        ranked_indices = list(range(len(retrieved_documents)))

    # Reorder documents and their corresponding source IDs
    retrieved_documents = [
        retrieved_documents[i] for i in ranked_indices
    ]

    retrieved_ids = [
        retrieved_ids[i] for i in ranked_indices
    ]

    # Generate the deterministic mock answer
    if retrieved_documents:

        top_chunk = retrieved_documents[0].strip()

        snippet = top_chunk[:200]

        if len(top_chunk) > 200:
            snippet += "..."

        answer = (
            "Based on the retrieved context: "
            + snippet
        )

    else:
        answer = "No relevant Zepto policy information was found."

    return {
        "answer": answer,
        "sources": retrieved_ids,
        "confidence": 1.0
    }

# ============================================================
def direct_answer(
    state: SupportState
):

    return {
        "answer": "I can only answer questions about Zepto policies right now.",
        "sources": [],
        "confidence": 1.0
    }
# ============================================================
# 10. ROUTING
# ============================================================

def route_question(
    state: SupportState
):

    if state["intent"] == "policy_question":

        return "policy"

    return "general"


# ============================================================
# 11. BUILD LANGGRAPH
# ============================================================

graph = StateGraph(
    SupportState
)

graph.add_node(
    "classify_intent",
    classify_intent
)

graph.add_node(
    "retrieve_and_answer",
    retrieve_and_answer
)

graph.add_node(
    "direct_answer",
    direct_answer
)

graph.add_edge(
    START,
    "classify_intent"
)

graph.add_conditional_edges(
    "classify_intent",
    route_question,
    {
        "policy": "retrieve_and_answer",
        "general": "direct_answer"
    }
)

graph.add_edge(
    "retrieve_and_answer",
    END
)

graph.add_edge(
    "direct_answer",
    END
)

support_graph = graph.compile()


# ============================================================
# 12. API SCHEMAS
# ============================================================

# ============================================================
# 12. API SCHEMAS
# ============================================================

class AskRequest(BaseModel):

    query: str = Field(
        min_length=1,
        description="Customer's question"
    )


class AskResponse(BaseModel):

    answer: str

    sources: list[str] = Field(
        default_factory=list
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0
    )


# ============================================================
# 13. FASTAPI ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "message": "Zepto Support Assistant is running"
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    logger.info("Received support request")

    if not MOCK_LLM:
        logger.warning("Real LLM mode requested but no provider configured.")
        raise HTTPException(
            status_code=501,
            detail="Real LLM mode is optional and has not been configured."
        )

    try:
        result = support_graph.invoke({
            "query": request.query,
            "intent": "",
            "answer": "",
            "sources": [],
            "confidence": 0.0
        })

        logger.info(
            "Request completed. Intent: %s | Sources retrieved: %d",
            result.get("intent"),
            len(result.get("sources", []))
        )

        return AskResponse(
            answer=result["answer"],
            sources=result["sources"],
            confidence=result["confidence"]
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Failed to process support request.")
        raise HTTPException(
            status_code=500,
            detail="Unable to process request."
        )