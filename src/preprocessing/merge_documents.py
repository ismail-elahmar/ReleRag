
import json
import re
import hashlib
from pathlib import Path

INPUT_FILES = [
    Path("data/raw/arxiv/documents_extracted.jsonl"),
    Path("data/raw/stackoverflow/questions.jsonl"),
    Path("data/raw/documentation/documentation.jsonl")
]

OUTPUT = Path("data/processed/documents.jsonl")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

def normalize(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def content_hash(text):
    return hashlib.sha256(
        normalize(text).encode("utf-8")
    ).hexdigest()

documents = []
seen = set()

for file_path in INPUT_FILES:

    if not file_path.exists():
        print("Fichier absent :", file_path)
        continue

    with open(file_path, "r", encoding="utf-8") as f:

        for line in f:

            doc = json.loads(line)
            text = doc.get("text", "").strip()

            if not text:
                continue

            fingerprint = content_hash(text)

            if fingerprint in seen:
                continue

            seen.add(fingerprint)

            # Ajouter les champs communs
            doc.setdefault("domain", "Artificial Intelligence")
            doc.setdefault("url", "")
            doc.setdefault("source", "Unknown")

            documents.append(doc)

with open(OUTPUT, "w", encoding="utf-8") as f:

    for doc in documents:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

print("Documents finaux :", len(documents))
print("Doublons supprimés :", len(seen))
