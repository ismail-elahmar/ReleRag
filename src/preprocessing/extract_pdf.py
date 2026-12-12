"""Extract text and metadata from every PDF under data/raw."""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
METADATA_FILE = RAW_DIR / "arxiv" / "metadata.jsonl"
OUTPUT_FILE = ROOT / "data" / "processed" / "documents_extracted.jsonl"

def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists(): return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False) + "\n")

def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())

def _metadata_by_pdf(metadata: list[dict]) -> dict[str, dict]:
    result = {}
    for doc in metadata:
        value = doc.get("pdf_path") or ""
        if value:
            result[_norm(Path(value.replace("\\", "/")).stem)] = doc
        doc_id = str(doc.get("document_id", "")).removeprefix("ARXIV_")
        if doc_id: result.setdefault(_norm(doc_id), doc)
    return result

def extract_all_pdfs() -> dict:
    metadata = _read_jsonl(METADATA_FILE)
    by_name = _metadata_by_pdf(metadata)
    pdfs = sorted(p for p in RAW_DIR.rglob("*.pdf") if p.is_file())
    documents, seen_hashes, matched_ids = [], {}, set()
    stats = {"pdf_found": len(pdfs), "extracted": 0, "failed": 0, "duplicates": 0,
             "arxiv_missing": 0, "pages": 0}
    for pdf_path in pdfs:
        digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        if digest in seen_hashes:
            stats["duplicates"] += 1
            documents[seen_hashes[digest]].setdefault("duplicate_paths", []).append(str(pdf_path.relative_to(ROOT)))
            continue
        relative = pdf_path.relative_to(ROOT).as_posix()
        source_meta = by_name.get(_norm(pdf_path.stem))
        if source_meta:
            doc = dict(source_meta)
            matched_ids.add(doc.get("document_id"))
        else:
            doc_id = "PDF_" + digest[:16]
            title = None
            try:
                with pymupdf.open(pdf_path) as probe: title = (probe.metadata or {}).get("title")
            except Exception: pass
            title = title.strip() if title and title.strip() else re.sub(r"[_-]+", " ", pdf_path.stem).strip()
            domain = "Deep Learning" if re.search(r"deep.?learning|dl[_ -]", title, re.I) else ("Machine Learning" if re.search(r"machine.?learning|\bml[_ -]|\bml\b", title, re.I) else "Course material")
            doc = {"document_id": doc_id, "title": title, "source": "Local PDF",
                   "source_type": "educational_material" if re.search(r"chapitre|chapter|course|cours", title, re.I) else "pdf_document",
                   "original_format": "PDF", "domain": domain, "pdf_path": relative,
                   "provenance": {"path": relative, "sha256": digest}}
        doc["pdf_path"] = relative
        doc.setdefault("provenance", {"path": relative, "sha256": digest})
        doc["provenance"].setdefault("sha256", digest)
        seen_hashes[digest] = len(documents)
        try:
            pages, page_count = [], 0
            with pymupdf.open(pdf_path) as pdf:
                page_count = len(pdf)
                for number, page in enumerate(pdf, 1):
                    body = page.get_text("text")
                    if body.strip(): pages.append(f"\n--- Page {number} ---\n{body}")
            doc.update(text="\n".join(pages).strip(), page_count=page_count,
                       extraction_status="success" if any(x.strip() for x in pages) else "no_text")
            stats["pages"] += page_count
            stats["extracted" if doc["extraction_status"] == "success" else "failed"] += 1
        except Exception as exc:
            doc.update(text="", extraction_status="error", extraction_error=str(exc))
            stats["failed"] += 1
        documents.append(doc)
    # Keep source records and explain absent files; never fabricate PDF content.
    for source in metadata:
        if source.get("document_id") in matched_ids: continue
        expected = (source.get("pdf_path") or "").replace("\\", "/")
        candidate = ROOT / expected if expected else None
        if candidate and candidate.exists(): continue
        missing = dict(source)
        missing["text"] = ""
        missing["extraction_status"] = "file_not_found"
        missing["pdf_path_expected"] = expected or None
        missing.setdefault("provenance", {"source_url": source.get("pdf_url") or source.get("url"), "metadata_file": "data/raw/arxiv/metadata.jsonl"})
        documents.append(missing)
        stats["arxiv_missing"] += 1
    # De-duplicate exact document IDs while retaining provenance.
    unique, ids = [], set()
    for row in documents:
        doc_id = row.get("document_id")
        if doc_id in ids:
            continue
        ids.add(doc_id); unique.append(row)
    _write_jsonl(OUTPUT_FILE, unique)
    stats["documents_written"] = len(unique)
    print("=== Extraction PDF ===")
    for key, value in stats.items(): print(f"{key}: {value}")
    print(f"sortie: {OUTPUT_FILE}")
    return stats

if __name__ == "__main__": extract_all_pdfs()
