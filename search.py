import boto3
import ollama
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, INDEX_NAME, REGION, VECTOR_BUCKET

model = SentenceTransformer(EMBEDDING_MODEL)

s3vectors = boto3.client(
    "s3vectors",
    region_name=REGION
)

while True:

    try:
        question = input("\nAsk your question (or 'exit'): ").strip()
    except (EOFError, KeyboardInterrupt):
        break

    if not question:
        continue

    if question.lower() == "exit":
        break

    # Generate query embedding locally
    embedding = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    # Search S3 Vectors
    response = s3vectors.query_vectors(
        vectorBucketName=VECTOR_BUCKET,
        indexName=INDEX_NAME,
        queryVector={
            "float32": embedding
        },
        topK=5,
        returnMetadata=True,
        returnDistance=True
    )

    # Extract relevant text
    context = "\n\n".join(
        item["metadata"]["text"]
        for item in response["vectors"]
    )

    # Generate answer using local LLM
    result = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the supplied context. "
                    "If the context is insufficient, say so."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {question}"
                )
            }
        ]
    )

    print(result["message"]["content"])