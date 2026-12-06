
import json
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. Chemins du projet
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = ROOT_DIR / "data" / "indexes"

INDEX_PATH = INDEX_DIR / "relerag.faiss"

METADATA_PATH = INDEX_DIR / "metadata.jsonl"


# ==========================================
# 2. Charger le modèle d'embedding
# ==========================================

# IMPORTANT :
# Utiliser exactement le même modèle que build_index.py

MODEL_NAME = "BAAI/bge-base-en-v1.5"

model = SentenceTransformer(MODEL_NAME)


# ==========================================
# 3. Charger l'index FAISS
# ==========================================

index = faiss.read_index(str(INDEX_PATH))


# ==========================================
# 4. Charger les métadonnées
# ==========================================

metadata = []

with open(
    METADATA_PATH,
    "r",
    encoding="utf-8"
) as f:

    for line in f:
        metadata.append(json.loads(line))


# Vérifier la correspondance
assert index.ntotal == len(metadata), (
    "Erreur : nombre de vecteurs différent "
    "du nombre de métadonnées."
)


# ==========================================
# 5. Fonction de recherche
# ==========================================

def retrieve(question, top_k=5):

    # Limiter K au nombre de vecteurs disponibles
    k = min(top_k, index.ntotal)

    if k == 0:
        return {
            "results": [],
            "search_time_seconds": 0.0
        }

    import time

    start_time = time.perf_counter()

    # Embedding de la question
    query_embedding = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    # Recherche FAISS
    scores, indices = index.search(
        query_embedding,
        k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        chunk = metadata[idx].copy()

        chunk["similarity_score"] = float(score)

        results.append(chunk)

    search_time = time.perf_counter() - start_time

    return {
        "results": results,
        "search_time_seconds": search_time
    }


# ==========================================
# 6. Tester le retriever
# ==========================================

if __name__ == "__main__":

    question = "What is machine learning?"

    output = retrieve(question, top_k=5)

    print("Question:", question)

    for i, chunk in enumerate(output["results"], 1):

        print("\nChunk:", i)

        print("ID:", chunk.get("chunk_id"))

        print("Score:", chunk["similarity_score"])

        print("Text:", chunk["text"][:300])

    print(
        "\nSearch time:",
        output["search_time_seconds"]
    )
