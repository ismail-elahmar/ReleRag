
import requests
import json
import time
import re
import html
from pathlib import Path
from bs4 import BeautifulSoup
from tqdm import tqdm

BASE_URL = "https://api.stackexchange.com/2.3"

OUTPUT_DIR = Path("data/raw/stackoverflow")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def clean_html(raw_html):
    soup = BeautifulSoup(raw_html or "", "html.parser")

    # Conserver le code dans le texte
    for code in soup.find_all("code"):
        code.replace_with(" " + code.get_text(" ", strip=True) + " ")

    text = soup.get_text(" ", strip=True)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

def collect_questions(tag, pages=2):

    documents = []

    for page in range(1, pages + 1):

        params = {
            "site": "stackoverflow",
            "tagged": tag,
            "sort": "votes",
            "order": "desc",
            "pagesize": 50,
            "page": page,
            "filter": "withbody"
        }

        response = requests.get(
            f"{BASE_URL}/questions",
            params=params,
            timeout=30
        )
        response.raise_for_status()

        data = response.json()

        for question in tqdm(data.get("items", [])):

            question_id = question["question_id"]

            # Récupérer les réponses de la question
            answer_params = {
                "site": "stackoverflow",
                "sort": "votes",
                "order": "desc",
                "pagesize": 5,
                "filter": "withbody"
            }

            answer_response = requests.get(
                f"{BASE_URL}/questions/{question_id}/answers",
                params=answer_params,
                timeout=30
            )
            answer_response.raise_for_status()

            answer_data = answer_response.json()

            answers = []

            for answer in answer_data.get("items", []):
                answers.append({
                    "text": clean_html(answer.get("body", "")),
                    "score": answer.get("score", 0),
                    "is_accepted": answer.get(
                        "is_accepted", False
                    )
                })

            document = {
                "document_id": f"SO_{question_id}",
                "title": question.get("title", ""),
                "question": clean_html(
                    question.get("body", "")
                ),
                "answers": answers,
                "tags": question.get("tags", []),
                "source": "Stack Overflow",
                "source_type": "forum_question_answer",
                "original_format": "HTML",
                "url": question.get("link", ""),
                "score": question.get("score", 0),
                "text": ""
            }

            # Construire le texte exploitable par le RAG
            answer_text = "\n".join(
                a["text"] for a in answers
            )

            document["text"] = (
                "Question: " + document["title"] + "\n" +
                document["question"] + "\n" +
                "Answers:\n" + answer_text
            )

            documents.append(document)

            time.sleep(0.1)

        if not data.get("has_more", False):
            break

    return documents

def main():

    all_documents = []
    seen_ids = set()

    tags = [
        "machine-learning",
        "scikit-learn",
        "deep-learning",
        "pytorch",
        "tensorflow",
        "nlp",
        "transformers",
        "bert",
        "pandas",
        "numpy"
    ]

    for tag in tags:

        print(f"Collecte du tag : {tag}")

        docs = collect_questions(tag, pages=2)

        for doc in docs:
            if doc["document_id"] not in seen_ids:
                seen_ids.add(doc["document_id"])
                all_documents.append(doc)

    output_file = OUTPUT_DIR / "questions.jsonl"

    with open(output_file, "w", encoding="utf-8") as f:
        for doc in all_documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print("Total de discussions :", len(all_documents))

if __name__ == "__main__":
    main()
