
import streamlit as st
import traceback
from src.rag.relerag import ask_relerag

st.set_page_config(
    page_title="ReleRAG",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 ReleRAG")
st.subheader("Intelligent Chunk Relevance Filtering for RAG")

question = st.text_area(
    "Posez votre question :",
    placeholder="Exemple : What is BERT and how does it work?"
)

if st.button("Envoyer la question"):

    if not question.strip():
        st.warning("Veuillez saisir une question.")

    else:
        with st.spinner("Recherche et génération en cours..."):

            try:
                result = ask_relerag(question)

                st.markdown("## Réponse")
                st.write(result["answer"])

                with st.expander("Chunks récupérés par FAISS"):
                    for i, chunk in enumerate(
                        result["retrieved_chunks"], 1
                    ):
                        st.write(f"### Chunk {i}")
                        st.write(chunk.get("text", ""))

                with st.expander("Chunks conservés par BERT-mini"):
                    for i, chunk in enumerate(
                        result["relevant_chunks"], 1
                    ):
                        st.write(f"### Chunk {i}")
                        st.write(chunk.get("text", ""))

            except Exception as e:
                st.error(f"Erreur : {repr(e)}")
                st.code(traceback.format_exc())