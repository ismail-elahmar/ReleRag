
import json
import re
import hashlib
import unicodedata
from pathlib import Path
from collections import Counter

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT = Path("data/processed/chunks.jsonl")

OUTPUT = Path("data/processed/chunks_cleaned.jsonl")

REJECTED = Path("data/processed/chunks_rejected.jsonl")

MIN_TEXT_LENGTH = 30

# ==========================================
# 2. NETTOYAGE DU TEXTE
# ==========================================

def clean_chunk_text(text):

    if not isinstance(text, str):
        return ""

    # Normalisation Unicode
    text = unicodedata.normalize("NFKC", text)

    # Supprimer les caractères nuls
    text = text.replace("\x00", "")

    # Supprimer certains caractères invisibles inutiles
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")

    # Supprimer les caractères de contrôle
    # en conservant les retours à la ligne et tabulations
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Cc"
        or char in "\n\t"
    )

    # Nettoyer les espaces horizontaux
    text = re.sub(r"[ \t]+", " ", text)

    # Nettoyer les espaces autour des lignes
    lines = [
        line.strip()
        for line in text.splitlines()
    ]

    # Supprimer les lignes vides consécutives
    text = "\n".join(
        line for line in lines if line
    )

    return text.strip()


# ==========================================
# 3. VALIDATION DE LA QUALITE
# ==========================================

def is_valid_chunk(text):

    # Chunk vide
    if not text:
        return False

    # Chunk trop court
    if len(text) < MIN_TEXT_LENGTH:
        return False

    # Aucun caractère alphanumérique
    if not any(char.isalnum() for char in text):
        return False

    return True


# ==========================================
# 4. SUPPRESSION DES DOUBLONS
# ==========================================

def get_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# ==========================================
# 5. TRAITEMENT DES CHUNKS
# ==========================================

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

stats = Counter()
seen = set()

with open(INPUT, "r", encoding="utf-8") as fin, \
     open(OUTPUT, "w", encoding="utf-8") as fout, \
     open(REJECTED, "w", encoding="utf-8") as frej:

    for line in fin:

        stats["total_input"] += 1

        try:
            chunk = json.loads(line)

            original_text = chunk.get("text", "")

            # Cleaning
            cleaned_text = clean_chunk_text(original_text)

            # Validation
            if not is_valid_chunk(cleaned_text):

                stats["rejected_quality"] += 1

                frej.write(
                    json.dumps(
                        {
                            "chunk_id": chunk.get("chunk_id"),
                            "reason": "Empty or low-quality text",
                            "text": original_text
                        },
                        ensure_ascii=False
                    ) + "\n"
                )

                continue

            # Deduplication dans le même document
            document_id = chunk.get("document_id", "")

            content_hash = get_hash(cleaned_text)

            duplicate_key = (document_id, content_hash)

            if duplicate_key in seen:

                stats["duplicates"] += 1
                continue

            seen.add(duplicate_key)

            # Remplacer le texte par le texte nettoyé
            chunk["text"] = cleaned_text

            # Sauvegarder
            fout.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )

            stats["kept"] += 1

        except (json.JSONDecodeError, AttributeError):
            stats["invalid_json"] += 1


# ==========================================
# 6. RAPPORT FINAL
# ==========================================

print("\n" + "=" * 50)
print("POST-CHUNKING CLEANING REPORT")
print("=" * 50)

print("Total chunks input :", stats["total_input"])
print("Chunks conserves   :", stats["kept"])
print("Chunks rejetes     :", stats["rejected_quality"])
print("Doublons supprimes :", stats["duplicates"])
print("JSON invalides     :", stats["invalid_json"])

print("\nFichier final :", OUTPUT)
print("Fichier rejetes :", REJECTED)

print("=" * 50)
