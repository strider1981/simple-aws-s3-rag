import boto3
from pathlib import Path
from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    INDEX_NAME,
    REGION,
    VECTOR_BUCKET,
)

FILE_PATH = "ssr-script.txt"

model = SentenceTransformer(EMBEDDING_MODEL)

s3vectors = boto3.client(
    "s3vectors",
    region_name=REGION
)

# Recreate the index so chunks from a previous run cannot linger
try:
    s3vectors.delete_index(
        vectorBucketName=VECTOR_BUCKET,
        indexName=INDEX_NAME
    )
    print("Deleted existing index")
except s3vectors.exceptions.NotFoundException:
    pass

s3vectors.create_index(
    vectorBucketName=VECTOR_BUCKET,
    indexName=INDEX_NAME,
    dimension=EMBEDDING_DIMENSION,
    distanceMetric="cosine",
    dataType="float32",
    metadataConfiguration={
        "nonFilterableMetadataKeys": ["text"]
    }
)

# Read and chunk text
text = Path(FILE_PATH).read_text(encoding="utf-8")
words = text.split()

chunks = [
    " ".join(words[i:i + 150])
    for i in range(0, len(words), 120)
]

# Generate embeddings locally
embeddings = model.encode(
    chunks,
    normalize_embeddings=True,
    show_progress_bar=True
)

# Prepare vector records
vectors = [
    {
        "key": f"chunk-{i}",
        "data": {
            "float32": embedding.tolist()
        },
        "metadata": {
            "text": chunks[i],
            "source": FILE_PATH,
            "chunk_id": i
        }
    }
    for i, embedding in enumerate(embeddings)
]

# Store vectors in batches
for i in range(0, len(vectors), 100):
    s3vectors.put_vectors(
        vectorBucketName=VECTOR_BUCKET,
        indexName=INDEX_NAME,
        vectors=vectors[i:i + 100]
    )

print(f"Stored {len(vectors)} vectors")