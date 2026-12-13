
import pandas as pd
import json
import re
import html

from pathlib import Path
from bs4 import BeautifulSoup


# ==========================================
# CONFIGURATION
# ==========================================

INPUT_FILE = Path("data/raw/stackoverflow/QueryResults.csv")

OUTPUT_FILE = Path(
    "data/raw/stackoverflow/questions.jsonl"
)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# NETTOYAGE HTML
# ==========================================

def clean_html(raw_html):

    if not isinstance(raw_html, str):
        return ""

    soup = BeautifulSoup(raw_html, "html.parser")

    # Conserver le contenu des blocs de code
    for code in soup.find_all(["code", "pre"]):
        code.replace_with(
            " CODE: " + code.get_text(" ", strip=True) + " "
        )

    text = soup.get_text(" ", strip=True)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# CONVERSION CSV -> JSONL
# ==========================================

def convert_csv_to_jsonl():

    df = pd.read_csv(INPUT_FILE)

    documents = {}

    for _, row in df.iterrows():

        question_id = int(row["QuestionId"])

        # Créer la question une seule fois
        if question_id not in documents:

            title = str(row["QuestionTitle"])

            question_body = clean_html(
                row["QuestionBody"]
            )

            tags = str(row["Tags"])

            documents[question_id] = {
                "document_id": f"SO_{question_id}",
                "title": title,
                "question": question_body,
                "answers": [],
                "tags": tags.replace("<", "").replace(">", "").split(),
                "source": "Stack Overflow",
                "source_type": "forum_question_answer",
                "original_format": "HTML",
                "url": f"https://stackoverflow.com/questions/{question_id}",
                "score": int(row["QuestionScore"]),
                "text": ""
            }

        # Ajouter la réponse si elle existe
        if pd.notna(row["AnswerId"]):

            answer_id = int(row["AnswerId"])

            existing_ids = {
                a["answer_id"]
                for a in documents[question_id]["answers"]
            }

            if answer_id not in existing_ids:

                documents[question_id]["answers"].append({
                    "answer_id": answer_id,
                    "text": clean_html(row["AnswerBody"]),
                    "score": int(row["AnswerScore"]),
                    "is_accepted": bool(row["IsAccepted"])
                })

    # Construire les documents finaux
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

        for doc in documents.values():

            # Trier les réponses par score
            doc["answers"].sort(
                key=lambda x: x["score"],
                reverse=True
            )

            answers_text = "\n".join(
                answer["text"]
                for answer in doc["answers"]
            )

            doc["text"] = (
                f"Question: {doc['title']}\n"
                f"{doc['question']}\n"
                f"Answers:\n{answers_text}"
            )

            f.write(
                json.dumps(doc, ensure_ascii=False) + "\n"
            )

    print("Conversion terminée !")
    print("Nombre de questions :", len(documents))
    print("Fichier :", OUTPUT_FILE)


if __name__ == "__main__":
    convert_csv_to_jsonl()
