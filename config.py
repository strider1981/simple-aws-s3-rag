"""Settings shared by ingest.py and search.py; override via environment variables."""

import os

REGION: str = os.environ.get("AWS_REGION", "us-east-1")
VECTOR_BUCKET: str = os.environ.get("VECTOR_BUCKET", "YOUR_S3_BUCKET_NAME")
INDEX_NAME: str = os.environ.get("INDEX_NAME", "YOUR_INDEX_NAME")

# Ingest and search must use the same model, and the index dimension must match it.
EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION: int = 384
