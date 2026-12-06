
import json
import re
import pymupdf

from pathlib import Path
from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

RAW_DIR = Path("data/raw/arxiv")
PDF_DIR = RAW_DIR / "pdf"

METADATA_FILE = RAW_DIR / "metadata.jsonl"
OUTPUT_FILE = RAW_DIR / "documents_extracted.jsonl"

PDF_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CHARGEMENT DES METADONNEES
# ==========================================

documents = []

with open(METADATA_FILE, "r", encoding="utf-8") as f:

    for line in f:
        if line.strip():
            documents.append(json.loads(line))

print("Nombre de documents :", len(documents))


# ==========================================
# 3. EXTRACTION DU TEXTE PDF
# ==========================================

success_count = 0
failed_count = 0
skipped_count = 0


for doc in tqdm(documents, desc="Extraction PDF"):

    pdf_path_value = doc.get("pdf_path")

    # --------------------------------------
    # Vérifier le chemin du PDF
    # --------------------------------------

    if not pdf_path_value:

        # Essayer de reconstruire le chemin
        arxiv_id = doc.get("document_id", "").replace(
            "ARXIV_", "", 1
        )

        if arxiv_id:
            safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", arxiv_id)
            pdf_path = PDF_DIR / f"{safe_id}.pdf"
        else:
            print("PDF ignoré : chemin absent")
            doc["text"] = ""
            doc["extraction_status"] = "missing_path"
            skipped_count += 1
            continue

    else:
        pdf_path = Path(pdf_path_value)

    # --------------------------------------
    # Vérifier l'existence du fichier
    # --------------------------------------

    if not pdf_path.exists():

        print(f"PDF introuvable : {pdf_path}")

        doc["text"] = ""
        doc["extraction_status"] = "file_not_found"
        skipped_count += 1

        continue

    # --------------------------------------
    # Vérifier que le fichier n'est pas vide
    # --------------------------------------

    if pdf_path.stat().st_size == 0:

        doc["text"] = ""
        doc["extraction_status"] = "empty_file"
        failed_count += 1

        continue

    # --------------------------------------
    # Extraction avec PyMuPDF
    # --------------------------------------

    try:

        pages = []

        with pymupdf.open(str(pdf_path)) as pdf:

            page_count = len(pdf)

            for page_number, page in enumerate(pdf, start=1):

                page_text = page.get_text("text")

                if page_text.strip():

                    pages.append(
                        f"\n--- Page {page_number} ---\n"
                        + page_text
                    )

        extracted_text = "\n".join(pages).strip()

        doc["text"] = extracted_text
        doc["page_count"] = page_count

        if extracted_text:

            doc["extraction_status"] = "success"
            success_count += 1

        else:

            doc["extraction_status"] = "no_text"
            failed_count += 1

            print(f"Aucun texte extrait : {pdf_path.name}")

    except Exception as error:

        print(f"Erreur PDF : {pdf_path.name}")
        print("Détail :", error)

        doc["text"] = ""
        doc["extraction_status"] = "error"
        failed_count += 1


# ==========================================
# 4. SAUVEGARDE JSONL
# ==========================================

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    for doc in documents:

        f.write(
            json.dumps(doc, ensure_ascii=False) + "\n"
        )


# ==========================================
# 5. STATISTIQUES
# ==========================================

print("\n========== RESULTATS EXTRACTION ==========")

print("Documents total       :", len(documents))
print("PDF extraits          :", success_count)
print("PDF en erreur         :", failed_count)
print("PDF ignorés           :", skipped_count)

print("\nFichier généré :", OUTPUT_FILE)

print("\nExtraction terminée !")
