"""Conservative text cleanup for extracted document records."""
from __future__ import annotations
import json, re, unicodedata
from pathlib import Path
from bs4 import BeautifulSoup
ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "processed" / "documents_extracted.jsonl"
OUTPUT = ROOT / "data" / "processed" / "documents_cleaned.jsonl"

def clean_text(text: str) -> str:
    if not text: return ""
    # Parse markup only when likely present; retain ordinary comparison/math symbols.
    if re.search(r"</?(?:html|body|p|div|span|br|table|tr|td|li|pre|code|sup|sub|h[1-6])\b", text, re.I):
        text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = BeautifulSoup(text, "html.parser").get_text(" ") if re.search(r"&(?:nbsp|amp|lt|gt|quot|#\d+|#x[\da-f]+);", text, re.I) else text
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00ad", "").replace("\ufeff", "")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in {"Cc", "Cf"})
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def clean_documents() -> dict:
    if not INPUT.exists(): raise FileNotFoundError(INPUT)
    total = empty = changed = 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with INPUT.open(encoding="utf-8") as src, OUTPUT.open("w", encoding="utf-8", newline="\n") as dst:
        for line in src:
            if not line.strip(): continue
            doc = json.loads(line); total += 1
            before = doc.get("text", "") or ""
            after = clean_text(before)
            if before != after: changed += 1
            doc["text"] = after
            if not after.strip(): empty += 1
            dst.write(json.dumps(doc, ensure_ascii=False) + "\n")
    stats = {"documents_read": total, "documents_cleaned": total-empty, "empty_documents_kept_for_audit": empty, "texts_changed": changed}
    print("=== Nettoyage ===")
    for key, value in stats.items(): print(f"{key}: {value}")
    print(f"sortie: {OUTPUT}")
    return stats

if __name__ == "__main__": clean_documents()
