
import json
from pathlib import Path
from transformers import AutoTokenizer

INPUT = Path("data/processed/documents_cleaned.jsonl")
OUTPUT = Path("data/processed/chunks.jsonl")

MODEL_NAME = "BAAI/bge-base-en-v1.5"

CHUNK_SIZE = 400
OVERLAP = 60
MIN_CHUNK_SIZE = 50

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME,local_files_only=True,token=False)
def create_chunks(text):

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    chunks = []
    start = 0

    while start < len(token_ids):

        end = min(start + CHUNK_SIZE, len(token_ids))

        current_ids = token_ids[start:end]

        chunk_text = tokenizer.decode(
            current_ids,
            skip_special_tokens=True
        )

        if len(current_ids) >= MIN_CHUNK_SIZE:
            chunks.append({
                "text": chunk_text,
                "start_token": start,
                "end_token": end
            })

        if end == len(token_ids):
            break

        start = end - OVERLAP

    return chunks

all_chunks = []

with open(INPUT, "r", encoding="utf-8") as f:

    for line in f:

        doc = json.loads(line)

        text = doc.get("text", "")
        chunks = create_chunks(text)

        for position, chunk in enumerate(chunks):

            chunk_doc = {
                "chunk_id": (
                    f"{doc['document_id']}_CHUNK_{position+1:04d}"
                ),
                "document_id": doc["document_id"],
                "title": doc.get("title", ""),
                "source": doc.get("source", ""),
                "source_type": doc.get("source_type", ""),
                "url": doc.get("url", ""),
                "domain": doc.get("domain", ""),
                "chunk_position": position,
                "start_token": chunk["start_token"],
                "end_token": chunk["end_token"],
                "text": chunk["text"]
            }

            all_chunks.append(chunk_doc)

with open(OUTPUT, "w", encoding="utf-8") as f:

    for chunk in all_chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("Nombre total de chunks :", len(all_chunks))
