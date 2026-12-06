
import json
import re
from pathlib import Path
from bs4 import BeautifulSoup

INPUT = Path("data/processed/documents.jsonl")
OUTPUT = Path("data/processed/documents_cleaned.jsonl")

def clean_text(text):

    # Supprimer les balises HTML restantes
    text = BeautifulSoup(text, "html.parser").get_text(" ")

    # Normaliser les espaces
    text = re.sub(r"\s+", " ", text)

    # Supprimer les caractères de contrôle
    text = "".join(
        char for char in text
        if char.isprintable() or char in "\n\t"
    )

    return text.strip()

cleaned = []
removed_empty = 0

with open(INPUT, "r", encoding="utf-8") as f:

    for line in f:

        doc = json.loads(line)
        doc["text"] = clean_text(doc.get("text", ""))

        if len(doc["text"]) < 100:
            removed_empty += 1
            continue

        cleaned.append(doc)

with open(OUTPUT, "w", encoding="utf-8") as f:

    for doc in cleaned:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

print("Documents conservés :", len(cleaned))
print("Documents vides/courts supprimés :", removed_empty)
