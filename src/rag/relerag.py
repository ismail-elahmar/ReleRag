
from src.retrieval.retriever import retrieve
from src.rag.gemini_client import generate_answer
from src.classifier.relevance_filter import filter_chunks


def ask_relerag(question):

    # 1. Recherche FAISS
    retrieval_output = retrieve(question, top_k=15)

    # Récupérer la liste des chunks
    retrieved_chunks = retrieval_output["results"]

    search_time = retrieval_output["search_time_seconds"]

    print("Nombre de chunks récupérés :", len(retrieved_chunks))
    print("Temps de recherche :", search_time)

    if not retrieved_chunks:
        return {
            "question": question,
            "retrieved_chunks": [],
            "relevant_chunks": [],
            "search_time": search_time,
            "answer": "Aucun chunk n'a été retrouvé par FAISS."
        }

    print("Premier chunk :", retrieved_chunks[0])
    print("Type du premier chunk :", type(retrieved_chunks[0]))

    # 2. Filtrage BERT-mini
    relevant_chunks = filter_chunks(
        question,
        retrieved_chunks
    )

    print("Nombre de chunks pertinents :", len(relevant_chunks))

    if not relevant_chunks:
        return {
            "question": question,
            "retrieved_chunks": retrieved_chunks,
            "relevant_chunks": [],
            "search_time": search_time,
            "answer": (
                "Aucun chunk n'a été considéré comme pertinent "
                "par BERT-mini."
            )
        }

    # 3. Génération Gemini
    answer = generate_answer(
        question,
        relevant_chunks
    )

    return {
        "question": question,
        "retrieved_chunks": retrieved_chunks,
        "relevant_chunks": relevant_chunks,
        "search_time": search_time,
        "answer": answer
    }
