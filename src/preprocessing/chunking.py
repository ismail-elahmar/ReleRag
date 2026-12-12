"""Token-aware chunking that carries document metadata forward."""
from __future__ import annotations
import json
from pathlib import Path
from transformers import AutoTokenizer
ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "processed" / "documents_cleaned.jsonl"
OUTPUT = ROOT / "data" / "processed" / "chunks.jsonl"
TOKENIZER_PATH = ROOT / "models" / "bert_mini" / "final model"
CHUNK_SIZE = 400
OVERLAP = 60
MIN_CHUNK_SIZE = 50

def create_chunks(text: str, tokenizer, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP, min_chunk_size: int = MIN_CHUNK_SIZE):
    ids = tokenizer.encode(text, add_special_tokens=False)
    limit = min(chunk_size, int(tokenizer.model_max_length) - tokenizer.num_special_tokens_to_add(pair=False))
    if limit <= 0 or overlap >= limit: raise ValueError("Limites de tokenizer/overlap incompatibles")
    chunks, start = [], 0
    while start < len(ids):
        end = min(start + limit, len(ids))
        if end - start < min_chunk_size: break
        decoded = tokenizer.decode(ids[start:end], skip_special_tokens=True)
        # Decoding and re-tokenizing can change boundaries around punctuation.
        # Shrink until the emitted text itself satisfies the tokenizer limit.
        while end > start and len(tokenizer.encode(decoded, add_special_tokens=False)) > limit:
            end -= 1
            decoded = tokenizer.decode(ids[start:end], skip_special_tokens=True)
        if end - start < min_chunk_size: break
        chunks.append({"text": decoded, "start_token": start, "end_token": end})
        if end == len(ids): break
        start = end - overlap
    return chunks

def chunk_documents() -> dict:
    if not INPUT.exists(): raise FileNotFoundError(INPUT)
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH), local_files_only=True)
    actual_limit = min(CHUNK_SIZE, int(tokenizer.model_max_length) - tokenizer.num_special_tokens_to_add(pair=False))
    documents = chunks_count = empty = short = 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with INPUT.open(encoding="utf-8") as src, OUTPUT.open("w", encoding="utf-8", newline="\n") as dst:
        for line in src:
            if not line.strip(): continue
            doc = json.loads(line); documents += 1
            text = doc.get("text", "") or ""
            if not text.strip(): empty += 1; continue
            parts = create_chunks(text, tokenizer)
            if not parts: short += 1
            for position, part in enumerate(parts):
                chunk = {k: v for k, v in doc.items() if k != "text"}
                chunk.update({"chunk_id": f"{doc.get('document_id','DOC_UNKNOWN')}_CHUNK_{position+1:04d}",
                              "document_id": doc.get("document_id"), "chunk_position": position,
                              "start_token": part["start_token"], "end_token": part["end_token"], "token_count": part["end_token"]-part["start_token"],
                              "text": part["text"]})
                # Independent quality assertion against the actual tokenizer.
                count = len(tokenizer.encode(chunk["text"], add_special_tokens=False))
                if count > actual_limit: raise AssertionError(f"Chunk d?passe la limite: {chunk['chunk_id']} ({count}>{actual_limit})")
                dst.write(json.dumps(chunk, ensure_ascii=False) + "\n"); chunks_count += 1
    stats = {"documents_read": documents, "chunks_written": chunks_count, "empty_documents_skipped": empty,
             "documents_below_minimum": short, "chunk_size": CHUNK_SIZE, "overlap": OVERLAP,
             "minimum_chunk_size": MIN_CHUNK_SIZE, "tokenizer_limit_without_special_tokens": actual_limit}
    print("=== Chunking ===")
    for key, value in stats.items(): print(f"{key}: {value}")
    print(f"sortie: {OUTPUT}")
    return stats

if __name__ == "__main__": chunk_documents()
