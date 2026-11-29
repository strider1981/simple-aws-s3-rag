# s3-vector-search

A small demo of question answering over a text file, using Amazon S3 Vectors for
search and a local LLM for the answer. The sample text is `ssr-script.txt` (Script of movie The Shawshank Redemption).

## How it works

**1. Ingest (`ingest.py`)** — run to load the text; each run replaces the index contents.

- Deletes the vector index if it exists and creates it fresh in your S3 vector bucket.
- Splits the text into chunks of 150 words, each overlapping the previous one by 30 words.
- Turns each chunk into a 384-number embedding with a local model (`all-MiniLM-L6-v2`).
- Stores each embedding in S3 Vectors, with the chunk's text attached as metadata.

**2. Search (`search.py`)** — run to ask questions.

- Embeds your question with the same model.
- Asks S3 Vectors for the 5 chunks closest in meaning to the question.
- Sends those chunks plus the question to a local LLM (`llama3.2:3b` via Ollama),
  which answers using only that text.

`config.py` holds the settings both scripts share (region, bucket, index, embedding
model), so they always use the same index and model.

## Setup

- AWS credentials with access to S3 Vectors, and an existing **vector bucket**.
- [Ollama](https://ollama.com) running locally, with the model pulled:
  `ollama pull llama3.2:3b`
- Python packages: `pip install boto3 sentence-transformers ollama`

## Run

```bash
export VECTOR_BUCKET=my-vector-bucket
export INDEX_NAME=my-index
# optional: export AWS_REGION=us-east-1 (the default)

python ingest.py   # load the text
python search.py   # ask questions; type 'exit' to quit
```
