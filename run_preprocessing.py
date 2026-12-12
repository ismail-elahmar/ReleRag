"""Run the three ReleRAG PDF preprocessing stages in order."""
from __future__ import annotations
import shutil
from datetime import datetime
from pathlib import Path
from src.preprocessing.extract_pdf import extract_all_pdfs
from src.preprocessing.clean_text import clean_documents
from src.preprocessing.chunking import chunk_documents
ROOT = Path(__file__).resolve().parent
OUTPUTS = [ROOT / "data/processed/documents_extracted.jsonl", ROOT / "data/processed/documents_cleaned.jsonl", ROOT / "data/processed/chunks.jsonl"]

def backup_existing_outputs() -> Path | None:
    existing = [path for path in OUTPUTS if path.exists()]
    if not existing: return None
    backup_root = ROOT / "data/processed/backups" / datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root.mkdir(parents=True, exist_ok=True)
    for path in existing:
        shutil.copy2(path, backup_root / path.name)
    print(f"Sauvegarde des sorties existantes: {backup_root}")
    return backup_root

def main() -> None:
    backup_existing_outputs()
    extraction = extract_all_pdfs()
    cleaning = clean_documents()
    chunking = chunk_documents()
    # Output integrity checks: JSONL parses, IDs are present and unique.
    for path in OUTPUTS:
        seen = set(); count = 0
        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                row = __import__("json").loads(line); count += 1
                key = "chunk_id" if "chunk_id" in row else "document_id"
                if not row.get(key): raise ValueError(f"{path.name}:{line_number}: {key} manquant")
                if key == "chunk_id" and row[key] in seen: raise ValueError(f"chunk_id dupliqu?: {row[key]}")
                seen.add(row[key])
        print(f"Contr?le JSONL OK: {path.name}, {count} lignes")
    print("Pr?processing termin?: extraction -> nettoyage -> chunking")

if __name__ == "__main__": main()
