
from transformers import AutoTokenizer

# 1. Charger le tokenizer BGE
MODEL_NAME = "BAAI/bge-base-en-v1.5"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# 2. Configuration
CHUNK_SIZE = 20
OVERLAP = 5
MIN_CHUNK_SIZE = 5

# 3. Petit texte de test
text = """
Machine Learning is a branch of Artificial Intelligence.
It allows computers to learn from data without being explicitly programmed.
There are several Machine Learning algorithms such as Random Forest,
Decision Trees, KNN and Logistic Regression.

Deep Learning is a subset of Machine Learning.
It uses artificial neural networks with multiple layers.
These networks are used in computer vision, natural language processing
and speech recognition.
"""

# 4. Fonction de Chunking
def create_chunks(text):

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    chunks = []
    start = 0

    while start < len(token_ids):

        end = min(start + CHUNK_SIZE, len(token_ids))

        current_ids = token_ids[start:end]

        chunk_text = tokenizer.decode(
            current_ids,
            skip_special_tokens=True
        )

        if len(current_ids) >= MIN_CHUNK_SIZE:
            chunks.append({
                "text": chunk_text,
                "start_token": start,
                "end_token": end
            })

        if end == len(token_ids):
            break

        start = end - OVERLAP

    return chunks


# 5. Exécuter le Chunking
chunks = create_chunks(text)

# 6. Afficher les résultats
print("=" * 60)
print("TEXTE ORIGINAL")
print("=" * 60)
print(text)

print("\nNombre total de tokens :", len(
    tokenizer.encode(text, add_special_tokens=False)
))

print("\nNombre total de chunks :", len(chunks))
for i in chunks:
    print(i)

for i, chunk in enumerate(chunks):

    print("\n" + "=" * 60)
    print(f"CHUNK {i + 1}")
    print("=" * 60)

    print("Start token :", chunk["start_token"])
    print("End token   :", chunk["end_token"])

    print("Nombre de tokens :", 
          chunk["end_token"] - chunk["start_token"])

    print("\nContenu :")
    print(chunk["text"])
