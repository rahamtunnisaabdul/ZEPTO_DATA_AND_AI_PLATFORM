# Zepto DATA AND AI PLATFORM

## Project Overview

This project demonstrates an end-to-end data and AI application workflow, covering data collection, preprocessing, exploratory data analysis, machine learning, semantic document retrieval, and REST API development. It is organized into three modules, each addressing a different stage of practical data and application development.

### Module 1: Data Collection and Preprocessing

**Objective:** Build a structured dataset from publicly available book information through web scraping and data preprocessing.

- Collected book information from the Books to Scrape website using Python, Requests, and BeautifulSoup.
- Extracted attributes including book title, category, price, rating, and availability.
- Processed and standardized the collected data using Pandas and NumPy.
- Converted textual ratings into numerical values, standardized availability fields, and converted GBP prices into INR using a fixed exchange rate.
- Organized the processed data into a structured format for downstream analysis.

**Technologies:** Python, Requests, BeautifulSoup, Pandas, NumPy.

### Module 2: Exploratory Data Analysis and Machine Learning

**Objective:** Analyze the Titanic dataset, identify patterns influencing passenger survival, and develop predictive models.

- Performed data cleaning, missing-value analysis, statistical analysis, and outlier detection.
- Explored relationships between passenger characteristics, class, gender, and survival outcomes using data visualization and correlation analysis.
- Developed and evaluated Logistic Regression, Decision Tree, and Random Forest classification models.
- Applied SMOTE to address class imbalance and compared model performance using precision, recall, F1-score, accuracy, and ROC-AUC.
- Used GridSearchCV for Random Forest hyperparameter tuning.
- Achieved a best classification accuracy of approximately 81% and an F1-score of 75% with the Random Forest + SMOTE experiment.

**Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, SMOTE, GridSearchCV.

### Module 3: Policy-Based AI Support Assistant


**Objective:** The Zepto Support Assistant is a Retrieval-Augmented Generation (RAG) application that answers customer questions using Zepto policy documents.

It uses locally generated embeddings, ChromaDB for vector storage and retrieval, LangGraph for workflow orchestration, and FastAPI for exposing the application as an API.


### Engineering Practices and Tools

- **Development:** Google Colab, Jupyter Notebook, VS Code.
- **Version Control:** Git and GitHub.
- **API Development and Validation:** FastAPI and Swagger UI.
- **Containerization:** Docker.
- **Testing and Observability:** Automated API tests and application logging.


- Designed a policy-based retrieval workflow to handle support queries using relevant policy documents.
- Processed policy content into embeddings using Sentence Transformers and stored the vector representations in ChromaDB.
- Implemented top-3 semantic retrieval to identify relevant policy information for incoming queries.
- Used LangGraph to organize the query-processing and response-handling workflow.
- Integrated the application with FastAPI through a `/ask` REST endpoint and validated API interactions using Swagger UI.
- Implemented five automated API tests and incorporated application logging.
- Prepared and verified Docker configuration to support reproducible application execution.

**Important implementation detail:** The default application operates in deterministic mock mode. It demonstrates semantic retrieval, policy-grounded response handling, and API integration, but does not currently use a configured real LLM provider for generative answer production. The mock-mode confidence value is hardcoded to `1.0` and should not be interpreted as a measured retrieval or answer-quality score.



The application supports two types of questions:

1. **Policy-related questions:** Retrieves relevant information from the Zepto policy documents.
2. **General questions:** Returns a predefined response explaining that the assistant only handles Zepto policy questions.

The default implementation runs in deterministic mock mode and does not require an external LLM API key.

## 2. Technologies Used

- Python
- Sentence Transformers (`all-MiniLM-L6-v2`)
- ChromaDB
- LangGraph
- FastAPI
- Pydantic
- Docker

## 3. Architecture

### Data ingestion and retrieval pipeline

The application follows this sequence:

1. **Document ingestion:** Reads the eight policy documents stored in the `docs/` directory.
2. **Text chunking:** Splits documents into chunks of approximately 300 characters with a 50-character overlap.
3. **Embedding generation:** Uses the `all-MiniLM-L6-v2` Sentence Transformer model to convert text chunks into vector embeddings.
4. **Vector storage:** Stores embeddings, document chunks, and metadata in the persistent ChromaDB collection `zepto_policies`.
5. **Retrieval:** Converts the user's query into an embedding and retrieves the three most similar chunks using cosine similarity.
6. **Answer generation:** Produces a deterministic answer from the retrieved context in mock mode.
7. **API response:** Returns the answer, source IDs, and confidence score through FastAPI.

### LangGraph workflow

```text
                  User Query
                      |
                      v
               classify_intent
                      |
                Conditional Edge
                 /          \
                /            \
       Policy Question    General Question
              |                 |
              v                 v
      retrieve_and_answer  direct_answer
              |                 |
              v                 |
        ChromaDB Retrieval       |
              |                 |
              v                 |
        Mock Answer              |
              \                 /
               \               /
                v             v
                 Final Response
                      |
                      v
                  FastAPI
                   /ask
```

## 4. Project Structure

support_assistant/
├── docs/
│   ├── doc_01.txt
│   ├── doc_02.txt
│   ├── doc_03.txt
│   ├── doc_04.txt
│   ├── doc_05.txt
│   ├── doc_06.txt
│   ├── doc_07.txt
│   └── doc_08.txt
├── chroma_db/
├── ingest.py
├── main.py
├── project_config.py
├── test_main.py
├── evaluate_rag.py
├── evaluate_answers.py
├── benchmark_retrieval.py
├── evaluation_questions.json
├── evaluation_results.json
├── answer_evaluation_results.json
├── benchmark_results.json
├── view_answers.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── README.md

## 5. Document Ingestion — `ingest.py`

The `ingest.py` script performs the document ingestion process.

- Reads all eight `.txt` policy documents from the `docs/` directory.
- Splits the text into chunks of approximately 300 characters with 50 characters of overlap.
- Generates vector embeddings using `all-MiniLM-L6-v2`.
- Stores the chunks and embeddings in ChromaDB.
- Uses `zepto_policies` as the collection name.
- Stores source filename and chunk index as metadata.
- Uses persistent storage so the vector database can be reused by the application.

### Run ingestion

```bash
python ingest.py
```

## 6. LangGraph Implementation — `main.py`

The application uses a `StateGraph` with a `TypedDict` state to manage the support workflow.

The graph contains three nodes:

### 1. `classify_intent`

Classifies the user's query using keyword-based rules.

The classifier uses keyword-based rules, including:

- Core keywords: delivery, return, refund, membership,
  tracking, cancel, gift card, support hours.
- Additional keywords: zepto pass, pass+, priority,
  order, packed, perishable, damaged, missing,
  incorrect item, replacement, pincode, ETA,
  live map, support, customer service, chat, email,
  phone, billing period, pickup, payment method.
  zepto pass, pass+, basic membership, priority, order, packed,
perishable, non-perishable, damaged, missing, incorrect item,
replacement, gift cards, pincode, ETA, estimated delivery,
live map, live location, support, customer service, chat, email,
phone, denomination, billing period, pickup, payment method

Queries containing these keywords are routed to the retrieval node. Other queries are routed to the direct-answer node.

### 2. `retrieve_and_answer`

- Generates an embedding for the user's query.
- Retrieves the top three most similar chunks from ChromaDB.
-Uses the highest-ranked retrieved chunk to produce a short deterministic response in mock mode. The response is a truncated context snippet rather than an LLM-generated answer.
- Returns the retrieved chunk IDs as sources.
- Sets the confidence score to `1.0` in mock mode.

The mock response follows this format:

```text
Based on the retrieved context: {top_chunk_snippet}
```

### 3. `direct_answer`

Handles general questions without performing document retrieval.

The fixed mock response is:

```text
I can only answer questions about Zepto policies right now.
```

The sources list is empty for general questions.

## 7. Prompt Design

The project defines a structured prompt template for a potential LLM-based answer-generation extension.

The prompt follows five components:

- **Role:** Defines the assistant as a Zepto customer support assistant.
- **Context:** Provides the retrieved policy information.
- **Task:** Instructs the assistant to answer using the supplied context.
- **Format:** Requests a structured JSON response.
- **Length:** Keeps answers concise.

### Constraints

- Do not answer using information not present in the context.
- Do not invent or assume Zepto policies.
- If the context does not contain the answer, clearly state that.

### Few-shot example

**Question:** How long does Zepto delivery take?

**Context:** Zepto standard delivery typically takes 10–30 minutes.

**Expected answer:** A concise response based on the supplied delivery policy context.

The current deterministic mock implementation does not send this prompt to an external LLM provider.

## 8. Output Schema — Pydantic

The API response is validated using Pydantic.

| Field | Type | Description |
|---|---|---|
| `answer` | string | Generated or predefined response |
| `sources` | list of strings | Retrieved document chunk IDs |
| `confidence` | float | Confidence score between 0 and 1 |

In mock mode, the confidence score is set to `1.0`.

**Note:** The confidence value is currently hardcoded to 1.0
in the mock implementation. It does not represent a
calibrated measure of answer accuracy or retrieval quality.


###  Retrieval Benchmark
The vector retrieval pipeline was evaluated against a TF-IDF keyword-based baseline using 40 curated policy questions.
Metric	Vector retrieval	TF-IDF baseline
Hit Rate@3	100% (40/40)	97.5% (39/40)
Average retrieval latency	17.65 ms	Not measured

Evaluation notes:
- Hit Rate@3 measures whether the expected source document was retrieved within the top three results. It does not measure answer accuracy.
- The vector pipeline retrieves document chunks, while the TF-IDF baseline searches whole policy documents. The retrieval units therefore differ.
- Vector retrieval latency measures query embedding and ChromaDB retrieval, not the complete API response time.
- Results are based on the 40 curated evaluation questions and are not a measure of live customer performance.

### Automated API Testing
The FastAPI application is tested using pytest and FastAPI's TestClient.

Five automated tests cover:
- Policy-related question handling.
- General-question fallback.
- Empty-query validation.
- Missing-query validation.
- API response schema.
Latest test result: 5 passed.

## 9. FastAPI Endpoint

The application exposes the following endpoint:

**POST `/ask`**

Request format:

```json
{
  "query": "How long does Zepto delivery take?"
}
```

### Example 1: Policy-related question

Request:

```json
{
  "query": "How long does Zepto delivery take?"
}
```

Example response:

```json
{
  "answer": "Based on the retrieved context: Delivery Policy Zepto standard delivery typically takes 10–30 minutes, depending on location and availability. Standard delivery is free for orders above INR 149. Orders below INR 149 incur a delivery...",
  "sources": [
    "doc_01_chunk_001",
    "doc_01_chunk_002",
    "doc_03_chunk_002"
  ],
  "confidence": 1.0
}
```

### Example 2: General question

Request:

```json
{
  "query": "Who is the Prime Minister of India?"
}
```

Example response:

```json
{
  "answer": "I can only answer questions about Zepto policies right now.",
  "sources": [],
  "confidence": 1.0
}
```

The source IDs and policy answer above are examples from the local mock implementation.

## 10. Running the Application Locally

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run document ingestion

```bash
python ingest.py
```

### Start the FastAPI server

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 7860 --reload
```

### Open API documentation

Visit:

```text
http://127.0.0.1:7860/docs
```

Use the interactive Swagger UI to test the `/ask` endpoint.

## 11. Mock and Real LLM Configuration

The application uses the `MOCK_LLM` environment variable.

| Setting | Behaviour |
|---|---|
| `MOCK_LLM` unset | Runs deterministic mock mode |
| `MOCK_LLM=1` | Runs deterministic mock mode |
| `MOCK_LLM=0` | Returns HTTP 501 because a real LLM provider has not been configured |

The mock implementation is the required offline baseline. It does not require an API key or external LLM call.

The structured prompt is defined for a possible future real LLM extension, but that integration is not implemented in the current version.

## 12. Docker

### Docker verification

The application was successfully built and tested locally
using Docker.

Verification included:

- Successful Docker image build.
- Embedding model loaded inside the container.
- ChromaDB connected with 15 document chunks.
- FastAPI server started successfully on port 7860.
- Policy-related API request returned HTTP 200.
- General-question API request returned HTTP 200.

The container was tested using the following command:

docker run -d --name zepto-support-api \
  -p 7860:7860 zepto-support-assistant

API documentation:

http://localhost:7860/docs


## 13. Configuration and Versioning

Project configuration is maintained centrally in `project_config.py`, including:
- Project version
- Embedding model name and revision label
- Policy dataset version label
- ChromaDB collection and distance metric
- Retrieval top-k value
- Document chunk size and overlap

project_config.py — central project, model, dataset and retrieval configuration.



test_main.py — automated API tests.



benchmark_retrieval.py — vector retrieval vs. TF-IDF benchmark.



benchmark_results.json — saved benchmark results.

## 14. Logging

The application uses Python's logging module to record:
- Application startup and project version
- Incoming support requests
- Request completion, intent, and retrieved source count
- Warnings and processing errors

Logs are written to the console and `support_assistant.log`.


## 15. Summary

The Zepto Support Assistant demonstrates an end-to-end offline RAG workflow using:

- Policy document ingestion and text chunking.
- Local embedding generation using Sentence Transformers.
- Persistent vector storage and similarity retrieval using ChromaDB.
- Intent classification and conditional routing using LangGraph.
- Structured API request and response validation using Pydantic.
- FastAPI-based application serving.
- Docker-based application packaging.

The implementation provides a deterministic offline baseline for answering questions about Zepto policies.
