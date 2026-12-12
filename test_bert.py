
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_PATH = "models/bert_mini/final model"

# Chargement du modèle entraîné
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()

def predict_relevance(question, chunk):

    inputs = tokenizer(
        question,
        chunk,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)

    predicted_class = torch.argmax(probabilities, dim=1).item()

    score = probabilities[0][1].item()

    label = "PERTINENT" if predicted_class == 1 else "NON PERTINENT"

    return label, score


# Test interactif
print("===== TEST BERT-MINI RELE RAG =====")

while True:

    question = input("\nVotre question (ou 'exit' pour quitter) : ")

    if question.lower() == "exit":
        break

    chunk = input("Saisir un chunk à tester : ")

    label, score = predict_relevance(question, chunk)

    print("\nRésultat :")
    print("Classe :", label)
    print("Score de pertinence :", round(score, 4))
