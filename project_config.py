
PROJECT_NAME = "Zepto Support Assistant"
PROJECT_VERSION = "1.0.0"

# Embedding configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_REVISION = "main"

# Retrieval configuration
VECTOR_DATABASE = "ChromaDB"
COLLECTION_NAME = "zepto_policies"
DISTANCE_METRIC = "cosine"
TOP_K = 3

# Dataset configuration
POLICY_DATASET_VERSION = "1.0.0"
POLICY_DOCUMENT_COUNT = 8

# Chunking configuration
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50

