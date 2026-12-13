
import arxiv
import json
import re
import requests
import time

from pathlib import Path
from tqdm import tqdm


# =====================================================
# 1. CONFIGURATION
# =====================================================

OUTPUT_DIR = Path("data/raw/arxiv")
PDF_DIR = OUTPUT_DIR / "pdf"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)

METADATA_FILE = OUTPUT_DIR / "metadata.jsonl"

MAX_RESULTS = 30


# =====================================================
# 2. UTILITAIRES
# =====================================================

def safe_filename(text):
    """Nettoyer un nom de fichier."""
    text = re.sub(r"[^a-zA-Z0-9_-]", "_", text)
    return text[:100]


def download_pdf(pdf_url, pdf_path):
    """Télécharger un PDF depuis arXiv."""

    if pdf_path.exists() and pdf_path.stat().st_size > 0:
        print(f"PDF déjà existant : {pdf_path.name}")
        return True

    try:
        response = requests.get(
            pdf_url,
            timeout=60,
            headers={
                "User-Agent": "ReleRAG/1.0 (academic research project)"
            }
        )

        response.raise_for_status()

        # Vérifier que la réponse est bien un PDF
        if not response.content.startswith(b"%PDF-"):
            print(f"Réponse invalide pour : {pdf_path.name}")
            return False

        pdf_path.write_bytes(response.content)

        return True

    except requests.RequestException as e:
        print(f"Erreur téléchargement {pdf_path.name}: {e}")
        return False


# =====================================================
# 3. COLLECTE ARXIV
# =====================================================

def collect_arxiv(max_results=MAX_RESULTS):

    print("\n========== COLLECTE ARXIV ==========\n")

    client = arxiv.Client(
        page_size=50,
        delay_seconds=3,
        num_retries=3
    )

    search = arxiv.Search(
        query=(
            "cat:cs.LG OR "
            "cat:cs.AI OR "
            "cat:cs.CL OR "
            "cat:cs.CV"
        ),
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )

    documents = []
    successful_downloads = 0
    failed_downloads = 0

    try:

        results = client.results(search)

        for result in tqdm(results, desc="Collecte arXiv"):

            arxiv_id = result.get_short_id()

            filename = safe_filename(arxiv_id) + ".pdf"
            pdf_path = PDF_DIR / filename

            # -----------------------------------------
            # Télécharger le PDF
            # -----------------------------------------

            downloaded = download_pdf(
                result.pdf_url,
                pdf_path
            )

            if downloaded:
                successful_downloads += 1
            else:
                failed_downloads += 1

            # -----------------------------------------
            # Construire les métadonnées
            # -----------------------------------------

            document = {
                "document_id": "ARXIV_" + safe_filename(arxiv_id),
                "title": result.title,
                "source": "arXiv",
                "source_type": "scientific_article",
                "original_format": "PDF",
                "url": result.entry_id,
                "pdf_url": result.pdf_url,
                "authors": [
                    author.name for author in result.authors
                ],
                "published": result.published.isoformat(),
                "updated": result.updated.isoformat(),
                "categories": result.categories,
                "abstract": result.summary,
                "pdf_path": str(pdf_path) if downloaded else None,
                "download_status": "success" if downloaded else "failed",
                "text": ""
            }

            documents.append(document)

            time.sleep(1)

    except Exception as e:
        print(f"\nErreur pendant la collecte arXiv : {e}")

    # =================================================
    # 4. SAUVEGARDE JSONL
    # =================================================

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        for doc in documents:
            f.write(
                json.dumps(doc, ensure_ascii=False) + "\n"
            )

    # =================================================
    # 5. STATISTIQUES
    # =================================================

    print("\n========== RÉSULTATS ==========")

    print(f"Articles collectés       : {len(documents)}")
    print(f"PDF téléchargés           : {successful_downloads}")
    print(f"Échecs de téléchargement  : {failed_downloads}")

    print(f"\nDossier PDF : {PDF_DIR}")
    print(f"Métadonnées : {METADATA_FILE}")

    print("\nCollecte terminée !")


# =====================================================
# 6. EXECUTION
# =====================================================

if __name__ == "__main__":
    collect_arxiv(max_results=30)
