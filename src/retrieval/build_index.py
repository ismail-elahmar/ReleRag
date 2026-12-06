
import json
import time
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer


# =====================================================
# 1. CONFIGURATION DES CHEMINS
# =====================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

CHUNKS_PATH = (
    ROOT_DIR / "data" / "processed" / "chunks_cleaned.jsonl"
)

INDEX_DIR = ROOT_DIR / "data" / "indexes"

INDEX_PATH = INDEX_DIR / "relerag.faiss"

METADATA_PATH = INDEX_DIR / "metadata.jsonl"


# =====================================================
# 2. CONFIGURATION DU MODELE
# =====================================================

MODEL_NAME = "BAAI/bge-base-en-v1.5"

BATCH_SIZE = 32


# =====================================================
# 3. CHARGER LES CHUNKS
# =====================================================

def load_chunks(path):

    chunks = []

    with open(path, "r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, start=1):

            if not line.strip():
                continue

            try:
                chunk = json.loads(line)

            except json.JSONDecodeError:
                print(f"Ligne JSON invalide : {line_number}")
                continue

            # Vérifier la présence du texte
            text = chunk.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            chunks.append(chunk)

    return chunks


# =====================================================
# 4. GENERER LES EMBEDDINGS
# =====================================================

def generate_embeddings(texts, model):

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return np.asarray(embeddings, dtype="float32")


# =====================================================
# 5. CONSTRUIRE L'INDEX FAISS
# =====================================================

def build_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    # IndexFlatIP = produit scalaire
    # Avec des vecteurs normalisés, cela correspond
    # à la similarité cosinus.

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# =====================================================
# 6. SAUVEGARDER LES METADONNEES
# =====================================================

def save_metadata(chunks, path):

    with open(path, "w", encoding="utf-8") as f:

        for chunk in chunks:

            metadata = {
                "chunk_id": chunk.get("chunk_id"),
                "document_id": chunk.get("document_id"),
                "text": chunk["text"],
                "title": chunk.get("title"),
                "source": chunk.get("source"),
                "url": chunk.get("url")
            }

            f.write(
                json.dumps(
                    metadata,
                    ensure_ascii=False
                ) + "\n"
            )


# =====================================================
# 7. PIPELINE PRINCIPAL
# =====================================================

def main():

    start_time = time.time()

    print("=" * 60)
    print("RELERAG - BUILD VECTOR INDEX")
    print("=" * 60)

    # Créer le dossier indexes
    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Charger les chunks
    print("\n[1] Loading cleaned chunks...")

    chunks = load_chunks(CHUNKS_PATH)

    if not chunks:
        raise ValueError("Aucun chunk valide trouvé.")

    print("Nombre de chunks :", len(chunks))

    # Charger le modèle
    print("\n[2] Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Model :", MODEL_NAME)

    # Générer les embeddings
    print("\n[3] Generating embeddings...")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = generate_embeddings(
        texts,
        model
    )

    print("Embeddings shape :", embeddings.shape)

    # Construire FAISS
    print("\n[4] Building FAISS index...")

    index = build_faiss_index(embeddings)

    print("Vectors indexed :", index.ntotal)

    # Sauvegarder FAISS
    print("\n[5] Saving FAISS index...")

    faiss.write_index(
        index,
        str(INDEX_PATH)
    )

    # Sauvegarder les métadonnées
    print("\n[6] Saving metadata...")

    save_metadata(
        chunks,
        METADATA_PATH
    )

    # Vérifier la correspondance
    assert index.ntotal == len(chunks)

    # Résumé
    elapsed_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("INDEX CREATED SUCCESSFULLY")
    print("=" * 60)

    print("Total chunks :", len(chunks))
    print("Embedding dimension :", embeddings.shape[1])
    print("FAISS index :", INDEX_PATH)
    print("Metadata :", METADATA_PATH)
    print("Execution time :", round(elapsed_time, 2), "seconds")


# =====================================================
# 8. EXECUTION
# =====================================================

if __name__ == "__main__":
    main()
