# ReleRAG

Projet académique de RAG qui ajoute un filtre de pertinence entraîné à la recherche documentaire. Le système récupère des passages proches d’une question, évalue chaque paire `(question, passage)` avec BERT-mini, puis transmet les passages retenus à Gemini pour produire une réponse.

## Vue d’ensemble

```text
Sources (PDF, arXiv, Stack Overflow, documentation)
        ↓
Collecte / conversion → extraction → nettoyage → découpage en chunks
        ↓
Embeddings BGE → index FAISS + métadonnées
        ↓
Question → recherche Top-K → filtre BERT-mini → génération Gemini
```

Le dépôt contient le code réutilisable et une notebook Kaggle utilisée pour préparer l’index et entraîner le classifieur. Les corpus, modèles et index locaux sont des artefacts volumineux et certains sont exclus de Git.

## Arborescence

```text
ReleRag/
├── app.py
├── run_preprocessing.py
├── requirements.txt
├── .env
├── data/                 # données brutes, préparées et index FAISS
├── models/               # modèle BERT-mini exporté
├── notebook/             # notebook Kaggle sauvegardée
├── src/
│   ├── collection/       # collecte/conversion des sources
│   ├── preprocessing/    # extraction, nettoyage et chunking
│   ├── retrieval/        # embeddings, FAISS et recherche
│   ├── classifier/       # filtre BERT-mini
│   └── rag/              # orchestration et génération
└── work/                 # sauvegardes de travail locales
```

## Rôle des dossiers et fichiers

### Fichiers à la racine

- `app.py` : interface Streamlit pour poser une question et voir la réponse, les passages retrouvés et ceux retenus.
- `run_preprocessing.py` : lance extraction PDF, nettoyage des documents et découpage en chunks. Sauvegarde les sorties existantes sous `data/processed/backups/` et vérifie JSONL et identifiants.
- `requirements.txt` : dépendances de collecte/prétraitement et Sentence Transformers/FAISS. L’application utilise aussi Streamlit, Transformers, PyTorch, `google-genai` et `python-dotenv`.
- `.env` : configuration locale, dont la clé Gemini. Ce fichier reste secret et n’est pas versionné.
- `.gitignore` : exclut entre autres secrets, corpus, index, modèles, fichiers temporaires.
- `image.png` : image présente à la racine du projet.

### `data/raw/` — sources

- `arxiv/` : PDF, métadonnées et textes extraits des articles arXiv.
- `stackoverflow/` : export `QueryResults.csv` et discussions converties en JSONL.
- `documentation/` : pages de documentation technique collectées.
- `Big_data/`, `machine_learning/`, `programming/` : PDF de cours utilisés comme sources.

### `data/processed/` — données préparées

- `documents_extracted.jsonl` : texte extrait des PDF.
- `documents_cleaned.jsonl` : texte normalisé et nettoyé.
- `documents.jsonl` : corpus fusionné/dédoublonné selon le script de fusion.
- `chunks.jsonl` : documents découpés en passages.
- `chunks_cleaned.jsonl` : chunks nettoyés, validés et dédoublonnés, prêts à l’encodage.
- `chunks_rejected.jsonl` : chunks rejetés au contrôle qualité (vide dans la copie examinée).
- `backups/` : copies datées d’anciennes sorties du prétraitement.
- `corpus/` : corpus Data Science distinct : `wiki.jsonl`, `se_threads.jsonl` et statistiques. `README_corpus.txt` documente ses sources Wikipedia et Data Science Stack Exchange.
- `Nouveau dossier/` : CSV de préparation des exemples (`candidates_to_annotate.csv`, `annotation_batch.csv`, `queries.csv`) et divisions `train.csv`, `validation.csv`, `test.csv`. Nom temporaire à remplacer par un nom explicite si souhaité.

Les fichiers JSONL contiennent un objet JSON par ligne. Les données locales ne sont pas nécessairement incluses dans un clone Git.

### `data/indexes/` — index vectoriels

- `relerag.faiss`, `relerag_v2.faiss`, `relerag_v3.faiss` : versions de l’index vectoriel.
- `faiss.index` : index chargé par la configuration actuelle du retriever.
- `metadata.jsonl`, `metadata_v2.jsonl`, `metadata_v3.jsonl`, `metadata_v4.jsonl` : textes et métadonnées liés aux vecteurs. La ligne `i` doit correspondre au vecteur `i` du bon index.

Les suffixes ne suffisent pas à prouver que les fichiers vont ensemble : conserver l’index et les métadonnées du même export Kaggle.

### `models/`

`models/bert_mini/final model/` contient le classifieur chargé par `src/classifier/relevance_filter.py`. `config.json`, `model.safetensors` et les fichiers tokenizer sont nécessaires à l’inférence ; `training_args.bin` garde les paramètres d’entraînement. `bert_mini.rar` est une archive du modèle.

### `notebook/`

`relerag-intelligent-chunk-relevance-filtering.ipynb` est la notebook Kaggle sauvegardée. Elle inspecte l’environnement, construit un index FAISS avec `BAAI/bge-base-en-v1.5`, sauvegarde les métadonnées dans le même ordre, prépare des paires question-chunk (pré-annotation par cross-encoder), crée les divisions train/validation/test et entraîne un classifieur basé sur `google/bert_uncased_L-4_H-256_A-4` (BERT-mini). Ses chemins `/kaggle/input` et `/kaggle/working` sont propres à Kaggle et doivent être adaptés en local.

### `src/collection/` — collecte et conversion

- `collect_arxiv.py` : recherche d’articles arXiv, téléchargement PDF et écriture de métadonnées.
- `collect_stackoverflow.py` : collecte via l’API Stack Exchange de questions/réponses sur plusieurs tags IA et Python.
- `convert_stackoverflow.py` : convertit l’export CSV en discussions JSONL et nettoie le HTML.
- `collect_docs.py` : récupère des pages Scikit-learn, PyTorch et Hugging Face.

### `src/preprocessing/` — préparation

- `extract_pdf.py` : extraction du texte et des métadonnées des PDF.
- `clean_text.py` : normalisation/nettoyage du texte documentaire.
- `merge_documents.py` : fusion des documents et dédoublonnage par contenu.
- `chunking.py` : découpe les documents en passages et crée des identifiants de chunk.
- `clean_chunks.py` : nettoie les chunks, écarte les textes vides/trop courts et dédoublonne par document.

### `src/retrieval/` — recherche vectorielle

- `build_index.py` : encode les chunks, construit l’index FAISS et écrit les métadonnées dans l’ordre correspondant.
- `retriever.py` : charge le modèle, l’index et les métadonnées, puis retourne les passages les plus similaires à la question.

### `src/classifier/`

- `relevance_filter.py` : charge BERT-mini, estime la pertinence de chaque paire question-chunk et garde celles dépassant le seuil initial de `0.5`.

### `src/rag/` — pipeline de réponse

- `relerag.py` : enchaîne recherche Top-15, filtrage puis génération.
- `gemini_client.py` : prépare le contexte documentaire et appelle Gemini via `GEMINI_API_KEY`; `GEMINI_MODEL` configure le modèle utilisé.
- `baseline.py` : fichier actuellement vide, réservé à une version de référence sans filtre.

## Installation et lancement

Python 3.10 ou 3.11 est recommandé. Créer un environnement virtuel puis installer les dépendances :

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
pip install streamlit transformers torch google-genai python-dotenv
```

Créer `.env` à la racine :

```env
GEMINI_API_KEY=votre_cle_api
GEMINI_MODEL=gemini-3.8-flash
```

Lancer l’interface :

```bash
streamlit run app.py
```

Rejouer extraction, nettoyage et chunking des PDF :

```bash
python run_preprocessing.py
```

Ce script ne collecte pas les sites et ne construit pas l’index. Les scripts de collecte nécessitent un accès réseau ; la conversion Stack Overflow attend le CSV au chemin défini dans le code.

## Cohérence du modèle et de l’index

La notebook crée l’index avec `BAAI/bge-base-en-v1.5`, mais `src/retrieval/retriever.py` est configuré avec `BAAI/bge-small-en-v1.5`. Ces modèles ne sont pas interchangeables. Pour rechercher dans l’index Kaggle, configurer le retriever avec exactement le modèle utilisé pour cet index ; sinon, reconstruire l’index avec le modèle local. Une dimension égale ne garantit pas que les poids du modèle correspondent.

Le retriever local charge `data/indexes/faiss.index` et `metadata_v4.jsonl`, tandis que la notebook exporte `relerag.faiss` et `metadata.jsonl` dans son répertoire Kaggle. Lors du transfert, vérifier que les deux fichiers proviennent du même export et garder leur correspondance de lignes.

## Flux de travail

1. Déposer ou collecter les sources dans `data/raw/`.
2. Convertir les formats externes si nécessaire (par exemple CSV Stack Overflow vers JSONL).
3. Extraire, nettoyer, fusionner puis découper les documents.
4. Utiliser le fichier de chunks nettoyés correspondant au corpus souhaité pour créer l’index.
5. Garder ensemble l’index FAISS, ses métadonnées et le nom exact du modèle d’embeddings.
6. Préparer et annoter les paires question-chunk, entraîner BERT-mini dans Kaggle, puis exporter le modèle vers `models/bert_mini/final model/`.
7. Lancer l’application : retrieval, filtre, puis réponse Gemini à partir du contexte retenu.

## Données et attribution

Les données collectées restent soumises aux licences et conditions des sites sources. Conserver les URL d’origine et vérifier les droits avant de redistribuer corpus et dérivés. `data/processed/corpus/README_corpus.txt` indique les exigences d’attribution du corpus Wikipedia/Data Science Stack Exchange.
