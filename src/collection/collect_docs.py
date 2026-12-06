
import requests
import json
import hashlib
from pathlib import Path
from bs4 import BeautifulSoup

PAGES = [
    {
        "url": "https://scikit-learn.org/stable/",
        "source": "Scikit-learn",
        "domain": "Machine Learning"
    },
    {
        "url": "https://pytorch.org/docs/stable/",
        "source": "PyTorch",
        "domain": "Deep Learning"
    },
    {
        "url": "https://huggingface.co/docs/transformers/",
        "source": "Hugging Face",
        "domain": "NLP"
    }
]

OUTPUT_DIR = Path("data/raw/documentation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

documents = []

for i, page in enumerate(PAGES):

    try:
        response = requests.get(
            page["url"],
            timeout=30,
            headers={"User-Agent": "ReleRAG-Academic-Research/1.0"}
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Supprimer les éléments non documentaires
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()

        title = soup.title.get_text(strip=True) if soup.title else page["source"]
        text = soup.get_text(" ", strip=True)

        documents.append({
            "document_id": f"DOC_{i+1:04d}",
            "title": title,
            "source": page["source"],
            "source_type": "official_documentation",
            "original_format": "HTML",
            "url": page["url"],
            "domain": page["domain"],
            "text": text
        })

    except requests.RequestException as error:
        print("Erreur :", page["url"], error)

with open(
    OUTPUT_DIR / "documentation.jsonl",
    "w",
    encoding="utf-8"
) as f:
    for doc in documents:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

print("Pages collectées :", len(documents))
