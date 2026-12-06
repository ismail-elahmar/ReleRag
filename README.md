# ReleRAG --- Intelligent Chunk Relevance Filtering for RAG

> **Projet académique de Deep Learning**\
> ReleRAG ajoute un classifieur de pertinence à un pipeline
> Retrieval-Augmented Generation (RAG). Après la recherche vectorielle,
> le système évalue chaque paire **(question, chunk)** et élimine les
> passages qui ne contribuent pas réellement à la réponse avant de
> transmettre le contexte au LLM.

------------------------------------------------------------------------

## 1. Présentation du projet

Un système RAG classique récupère les passages les plus proches d'une
question à l'aide d'un moteur de recherche, puis transmet ces passages à
un grand modèle de langage (LLM). Cependant, un chunk peut être proche
du sujet sans contenir une information utile pour répondre à la
question.

**ReleRAG** ajoute une étape de filtrage supervisé basée sur
**BERT-mini** :

1.  L'utilisateur pose une question.
2.  Le retriever recherche les `Top-K` chunks dans l'index vectoriel
    FAISS.
3.  Le classifieur reçoit chaque paire `(question, chunk)`.
4.  Il estime si le chunk est pertinent (`1`) ou non pertinent (`0`).
5.  Seuls les chunks retenus sont transmis au LLM.
6.  Le LLM génère une réponse à partir du contexte filtré.

### Objectifs

-   Constituer un corpus documentaire hétérogène autour de l'IA, du
    Machine Learning, du Deep Learning, de Python et des technologies
    associées.
-   Extraire, nettoyer et découper les documents en chunks.
-   Construire un index vectoriel avec des embeddings et FAISS.
-   Préparer un dataset de paires question/chunk annotées.
-   Entraîner ou adapter un petit classifieur de pertinence.
-   Comparer un RAG classique et ReleRAG sur la qualité des réponses, le
    filtrage et le temps d'exécution.

------------------------------------------------------------------------

## 2. Architecture fonctionnelle

``` text
                         SOURCES DOCUMENTAIRES
              arXiv | Stack Overflow | Documentation
                                |
                                v
                         COLLECTE / IMPORT
                                |
                                v
                      EXTRACTION ET NETTOYAGE
                                |
                                v
                         CHUNKING / VALIDATION
                                |
                                v
                    EMBEDDINGS + INDEX VECTORIEL
                              (FAISS)
                                |
QUESTION ----------------------+
   |
   v
Embedding de la question
   |
   v
Recherche Top-K dans FAISS
   |
   v
Paires (question, chunk)
   |
   v
Classifieur de pertinence BERT-mini
          /                         \
         v                           v
   Pertinent (1)               Non pertinent (0)
         |                           |
         v                           v
   Chunks conservés             Chunks écartés
         |
         v
   Contexte filtré
         |
         v
   LLM / Génération
         |
         v
   Réponse finale
```

### Deux phases de fonctionnement

-   **Phase hors ligne (préparation)** : collecte des sources,
    extraction, nettoyage, chunking, construction de l'index,
    création/annotation du dataset et entraînement du classifieur.
-   **Phase en ligne (question/réponse)** : retrieval, classification
    des chunks, filtrage et génération de la réponse.

> **À distinguer :** le score de similarité FAISS sert à retrouver des
> candidats proches. Il ne représente pas la probabilité qu'un chunk
> réponde à la question. Le classifieur BERT-mini effectue cette seconde
> décision.

------------------------------------------------------------------------

## 3. Structure du dépôt

L'arborescence ci-dessous correspond à l'organisation actuelle du dépôt.
Certains fichiers de sortie ou modules pourront être ajoutés au fur et à
mesure de l'intégration.

``` text
ReleRAG/
│
├── data/
│   ├── raw/                         # Données brutes téléchargées/importées
│   └── processed/
│       ├── documents.jsonl          # Documents extraits et harmonisés
│       ├── chunks.jsonl             # Chunks produits par le chunking
│       └── chunks_cleaned.jsonl     # Chunks nettoyés/validés
│
├── notebook/
│   ├── create_dataset.ipynb         # Préparation des paires question/chunk
│   └── candidates_to_annotate.csv   # Candidats à annoter ou à labelliser
│
├── src/
│   ├── collection/
│   │   ├── collect_arxiv.py         # Collecte des documents arXiv
│   │   ├── collect_docs.py          # Collecte/import de documentations
│   │   ├── collect_stackoverflow.py # Traitement de données Stack Overflow
│   │   └── convert_stackoverflow.py # Conversion au format commun du projet
│   │
│   ├── preprocessing/
│   │   ├── extract_pdf.py           # Extraction du texte des PDF
│   │   ├── clean_text.py            # Nettoyage au niveau document
│   │   ├── merge_documents.py       # Fusion/harmonisation des documents
│   │   ├── chunking.py              # Découpage des documents en chunks
│   │   └── clean_chunks.py          # Nettoyage/validation des chunks
│   │
│   ├── retrieval/
│   │   ├── build_index.py           # Création de l'index FAISS
│   │   └── retriever.py             # Recherche Top-K
│   │
│   └── rag/                         # Pipeline RAG (à compléter/intégrer)
│
├── README.md
└── requirements.txt                 # Dépendances Python (à maintenir)
```

### Rôle des dossiers

  -----------------------------------------------------------------------
  Dossier                             Responsabilité
  ----------------------------------- -----------------------------------
  `data/raw/`                         Conserver les données d'origine
                                      avant transformation.

  `data/processed/`                   Conserver les documents et chunks
                                      après extraction et prétraitement.

  `notebook/`                         Développer et expérimenter la
                                      préparation du dataset de
                                      classification.

  `src/collection/`                   Récupérer ou convertir les
                                      différentes sources documentaires.

  `src/preprocessing/`                Transformer les données brutes en
                                      chunks propres.

  `src/retrieval/`                    Construire l'index vectoriel et
                                      rechercher les chunks pertinents.

  `src/rag/`                          Regrouper les pipelines RAG de
                                      référence et ReleRAG.
  -----------------------------------------------------------------------

### Rôle détaillé des scripts

  -----------------------------------------------------------------------
  Fichier                             Rôle
  ----------------------------------- -----------------------------------
  `collect_arxiv.py`                  Récupérer les métadonnées et/ou
                                      fichiers des publications arXiv.

  `collect_docs.py`                   Importer les pages ou fichiers de
                                      documentations techniques.

  `collect_stackoverflow.py`          Traiter les données Stack Overflow
                                      téléchargées manuellement.

  `convert_stackoverflow.py`          Convertir les données exportées en
                                      documents au format commun attendu
                                      par le projet.

  `extract_pdf.py`                    Extraire le contenu textuel des
                                      fichiers PDF.

  `clean_text.py`                     Nettoyer le texte complet :
                                      espaces, caractères parasites,
                                      éléments inutiles, etc.

  `merge_documents.py`                Fusionner et harmoniser les
                                      documents provenant de différentes
                                      sources.

  `chunking.py`                       Diviser les documents en fragments
                                      de taille contrôlée, éventuellement
                                      avec overlap.

  `clean_chunks.py`                   Éliminer les chunks vides, trop
                                      courts, dupliqués ou inutilisables.

  `build_index.py`                    Encoder les chunks et sauvegarder
                                      l'index vectoriel FAISS ainsi que
                                      les métadonnées associées.

  `retriever.py`                      Encoder une question et retourner
                                      les `Top-K` chunks les plus proches
                                      dans FAISS.

  `create_dataset.ipynb`              Préparer les couples question/chunk
                                      utilisés pour entraîner et évaluer
                                      le classifieur.
  -----------------------------------------------------------------------

> La présence d'un fichier dans l'arborescence ne garantit pas que son
> implémentation soit finalisée. Consulter le code et les sorties de
> chaque script avant de considérer une étape comme validée.

------------------------------------------------------------------------

## 4. Installation et environnement

### Prérequis

-   Python 3.10 ou version compatible avec les dépendances du projet.
-   Git.
-   Un environnement virtuel Python recommandé.
-   Un compte Kaggle si l'entraînement est réalisé sur Kaggle GPU.

### Cloner le dépôt

``` bash
git clone <URL_DU_DEPOT_GITHUB>
cd ReleRAG
```

### Créer un environnement virtuel

**Windows PowerShell :**

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS :**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### Installer les dépendances

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si `requirements.txt` n'est pas encore complet, ajouter les
bibliothèques réellement utilisées par les scripts, par exemple :

``` bash
pip install pandas numpy tqdm requests beautifulsoup4
pip install pymupdf sentence-transformers faiss-cpu
pip install transformers datasets accelerate scikit-learn torch
```

> Installer PyTorch selon l'environnement CPU/GPU utilisé. Sur Kaggle,
> l'environnement fournit généralement déjà une installation de PyTorch
> compatible avec le GPU sélectionné. Éviter de réinstaller une version
> incompatible sans vérifier `torch.cuda.is_available()`.

------------------------------------------------------------------------

## 5. Collecte des données

Le corpus du projet est multi-domaine. Les sources prévues sont :

-   **arXiv** : articles scientifiques, notamment en IA, Machine
    Learning, Deep Learning et NLP.
-   **Stack Overflow** : questions et réponses techniques.
-   **Documentation** : documentations officielles de bibliothèques et
    frameworks.

Pour chaque document, conserver autant que possible les métadonnées :
identifiant, titre, source, URL, date et type de contenu. Ces
informations facilitent la traçabilité et l'évaluation.

### 5.1 Stack Overflow --- téléchargement manuel obligatoire

Pour ce projet, les données Stack Overflow doivent être téléchargées
manuellement depuis Stack Exchange Data Explorer :

**Lien :** https://data.stackexchange.com/stackoverflow/query/new

1.  Ouvrir le lien.
2.  Choisir la base `stackoverflow`.
3.  Copier la requête SQL ci-dessous dans l'éditeur.
4.  Cliquer sur **Run Query**.
5.  Vérifier les résultats.
6.  Télécharger/exporter les résultats au format CSV.
7.  Placer le CSV téléchargé dans le dossier de données brutes prévu par
    le projet, par exemple `data/raw/stackoverflow/`.
8.  Exécuter le script de conversion `convert_stackoverflow.py` pour
    transformer le CSV au format documentaire commun du projet.

#### Requête SQL utilisée

La requête sélectionne des questions et leurs réponses, avec des
informations comme les tags, scores, dates, nombre de vues et indicateur
de réponse acceptée. Les tags couvrent plusieurs domaines techniques
liés à l'IA et à la programmation.

``` sql
SELECT TOP 50000

    q.Id AS QuestionId,
    q.Title AS QuestionTitle,
    q.Body AS QuestionBody,
    q.Tags,
    q.Score AS QuestionScore,
    q.ViewCount,
    q.AnswerCount,
    q.AcceptedAnswerId,
    q.CreationDate AS QuestionDate,

    a.Id AS AnswerId,
    a.Body AS AnswerBody,
    a.Score AS AnswerScore,

    CASE
        WHEN a.Id = q.AcceptedAnswerId THEN 1
        ELSE 0
    END AS IsAccepted

FROM Posts q

LEFT JOIN Posts a
    ON a.ParentId = q.Id
    AND a.PostTypeId = 2

WHERE
    q.PostTypeId = 1
    AND (
        q.Tags LIKE '%<python>%'
        OR q.Tags LIKE '%<machine-learning>%'
        OR q.Tags LIKE '%<scikit-learn>%'
        OR q.Tags LIKE '%<deep-learning>%'
        OR q.Tags LIKE '%<pytorch>%'
        OR q.Tags LIKE '%<tensorflow>%'
        OR q.Tags LIKE '%<nlp>%'
        OR q.Tags LIKE '%<transformers>%'
        OR q.Tags LIKE '%<bert>%'
        OR q.Tags LIKE '%<pandas>%'
        OR q.Tags LIKE '%<numpy>%'
    )

ORDER BY
    q.Score DESC,
    a.Score DESC
```

#### Comprendre les colonnes retournées

  -----------------------------------------------------------------------
  Colonne                             Description
  ----------------------------------- -----------------------------------
  `QuestionId`                        Identifiant de la question Stack
                                      Overflow.

  `QuestionTitle`                     Titre de la question.

  `QuestionBody`                      Corps de la question, généralement
                                      au format HTML.

  `Tags`                              Tags associés à la question.

  `QuestionScore`                     Score de la question.

  `ViewCount`                         Nombre de vues de la question.

  `AnswerCount`                       Nombre de réponses.

  `AcceptedAnswerId`                  Identifiant de la réponse acceptée,
                                      s'il y en a une.

  `QuestionDate`                      Date de création de la question.

  `AnswerId`                          Identifiant de la réponse. Peut
                                      être NULL lorsqu'aucune réponse ne
                                      correspond à la jointure.

  `AnswerBody`                        Corps de la réponse, généralement
                                      au format HTML.

  `AnswerScore`                       Score de la réponse.

  `IsAccepted`                        `1` si la réponse est la réponse
                                      acceptée, sinon `0`.
  -----------------------------------------------------------------------

#### Comprendre la sélection multi-domaine

La clause `q.Tags LIKE ...` permet de sélectionner les questions
contenant au moins l'un des tags listés. La requête couvre notamment :

-   Programmation : `python`
-   Machine Learning : `machine-learning`, `scikit-learn`
-   Deep Learning : `deep-learning`, `pytorch`, `tensorflow`
-   NLP et modèles de langage : `nlp`, `transformers`, `bert`
-   Analyse de données : `pandas`, `numpy`

**Important concernant `TOP 50000` :** la limite s'applique aux lignes
du résultat SQL après la jointure entre questions et réponses. Une
question ayant plusieurs réponses peut donc produire plusieurs lignes.
Ce n'est pas nécessairement une limite de 50 000 questions distinctes.

**Important concernant le format :** `QuestionBody` et `AnswerBody`
contiennent du HTML. Il faut retirer les balises et normaliser le texte
avant le chunking. Conserver les identifiants de question/réponse pour
ne pas perdre leur relation.

**Attention aux droits et à l'attribution :** respecter les conditions
de Stack Exchange et la licence applicable aux contenus exportés.
Conserver les URLs/identifiants d'origine et les informations
d'attribution. Ne pas republier dans GitHub un export volumineux de
contenus tiers sans avoir vérifié les conditions applicables.

------------------------------------------------------------------------

## 6. Prétraitement des documents

Les différentes sources doivent être converties vers une structure
commune.

### 6.1 Extraction

-   Pour les PDF : extraire le texte avec `extract_pdf.py`.
-   Pour Stack Overflow : lire le CSV exporté et convertir les champs
    HTML en texte brut.
-   Pour les documentations : récupérer le contenu textuel et conserver
    l'URL de la page.

### 6.2 Nettoyage des documents

`clean_text.py` doit notamment :

-   normaliser les espaces et les retours à la ligne ;
-   retirer les balises HTML et éléments de navigation inutiles ;
-   éliminer les caractères parasites ;
-   gérer les documents vides ou trop courts ;
-   préserver les éléments techniques utiles (code, noms de fonctions,
    paramètres, erreurs).

### 6.3 Fusion des documents

`merge_documents.py` harmonise les documents issus de plusieurs sources
dans un format commun. Il est important de garder les métadonnées de
provenance.

### 6.4 Chunking

`chunking.py` divise chaque document en petits fragments appelés
**chunks**. Une configuration initiale possible est de 300 à 500 tokens
par chunk avec un chevauchement de 50 à 100 tokens ; ces valeurs doivent
être adaptées et testées sur le corpus réel.

L'overlap permet de préserver une partie du contexte entre deux chunks
consécutifs.

### 6.5 Nettoyage des chunks

`clean_chunks.py` valide les chunks produits :

-   suppression des textes vides ;
-   suppression des doublons ;
-   retrait des fragments trop courts ou inutilisables ;
-   vérification des identifiants et métadonnées.

Fichiers de sortie actuellement prévus/présents dans le projet :

-   `documents.jsonl`
-   `chunks.jsonl`
-   `chunks_cleaned.jsonl`

Le format JSONL contient un objet JSON par ligne. Exemple indicatif :

``` json
{
  "chunk_id": "doc_001_chunk_0001",
  "document_id": "doc_001",
  "source": "stackoverflow",
  "title": "Example question",
  "text": "The actual text of the chunk...",
  "url": "https://stackoverflow.com/questions/..."
}
```

Le schéma exact doit rester cohérent avec celui utilisé par les scripts
du dépôt.

------------------------------------------------------------------------

## 7. Embeddings et index vectoriel FAISS

### 7.1 Embeddings

Le projet a envisagé le modèle `BAAI/bge-base-en-v1.5` avec Sentence
Transformers pour encoder les chunks en vecteurs.

Chaque chunk est transformé en embedding numérique. Les vecteurs sont
ensuite stockés dans un index FAISS afin d'effectuer une recherche
rapide.

### 7.2 Construction de l'index --- `build_index.py`

Responsabilités attendues :

1.  Charger `chunks_cleaned.jsonl`.
2.  Extraire le texte de chaque chunk.
3.  Encoder les textes avec le modèle d'embeddings choisi.
4.  Convertir les vecteurs au format `float32`.
5.  Normaliser les embeddings si la recherche utilise le produit
    scalaire comme approximation de la similarité cosinus.
6.  Créer l'index FAISS.
7.  Sauvegarder l'index et les métadonnées dans le même ordre.

Exemple de sorties attendues :

``` text
data/
└── indexes/
    ├── relerag.faiss
    └── metadata.jsonl
```

### 7.3 Recherche --- `retriever.py`

Le retriever doit :

1.  Recevoir une question.
2.  Encoder la question avec le même modèle d'embeddings.
3.  Rechercher les `Top-K` vecteurs les plus proches dans FAISS.
4.  Récupérer les métadonnées correspondant aux indices retournés.
5.  Retourner le texte, les identifiants, les métadonnées et le score de
    similarité.

Exemple d'interface souhaitée :

``` python
results = retrieve(
    question="What is an embedding?",
    top_k=15
)
```

**Contrôles importants :**

-   Le nombre de métadonnées doit être égal au nombre de vecteurs de
    l'index.
-   L'ordre des métadonnées doit correspondre exactement à l'ordre des
    vecteurs.
-   Le modèle d'embeddings utilisé lors de la recherche doit être
    identique à celui de la construction de l'index.

------------------------------------------------------------------------

## 8. Création du dataset de pertinence

Le classifieur apprend à partir de paires :

``` text
(question, chunk, label)
```

-   `label = 1` : le chunk contient une information utile pour répondre
    à la question.
-   `label = 0` : le chunk ne contribue pas à la réponse, même s'il
    parle d'un sujet proche.

### 8.1 Génération des candidats

Il ne faut pas associer chaque question à tous les chunks du corpus :
cela crée énormément de paires inutiles.

La stratégie recommandée :

1.  Préparer des questions représentatives des domaines du corpus.
2.  Pour chaque question, appeler le retriever FAISS.
3.  Récupérer par exemple les 15 à 20 premiers chunks.
4.  Ajouter, si nécessaire, des **hard negatives** : des chunks proches
    thématiquement mais qui ne répondent pas à la question.
5.  Enregistrer les paires dans `candidates_to_annotate.csv`.

Colonnes recommandées :

``` text
question_id,question,chunk_id,document_id,chunk,similarity_score,label
```

### 8.2 Annotation manuelle ou automatique

Le fichier `candidates_to_annotate.csv` contient les candidats. Un label
vide ou `None` signifie **non annoté** ; cela ne signifie pas que le
chunk est négatif.

Deux possibilités sont étudiées dans le projet :

-   **Annotation humaine** : une ou plusieurs personnes attribuent les
    labels 0 et 1 selon une règle commune.
-   **Pré-annotation automatique par Cross-Encoder** : un modèle
    pré-entraîné attribue un score de pertinence à chaque paire. Les
    prédictions peuvent accélérer la préparation, mais doivent être
    contrôlées.

### 8.3 Pré-annotation avec Cross-Encoder

Le modèle envisagé est :

`cross-encoder/ms-marco-MiniLM-L-6-v2`

Un Cross-Encoder lit ensemble la question et le chunk. Il produit un
score de pertinence pour la paire, contrairement à un modèle bi-encodeur
qui encode séparément les textes.

Exemple indicatif :

``` python
from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

pairs = [
    ("What is an embedding?", "An embedding represents text as a vector."),
    ("What is an embedding?", "The Python language was first released in 1991.")
]

scores = model.predict(pairs)

for pair, score in zip(pairs, scores):
    print(score, pair)
```

#### Précautions indispensables

-   Ce modèle est entraîné sur MS MARCO et ses scores ne sont pas
    automatiquement des probabilités calibrées.
-   Ne pas supposer qu'un score supérieur à `0.5` signifie toujours
    pertinent.
-   Définir les seuils à partir d'un échantillon vérifié manuellement.
-   Prévoir une zone d'incertitude : les paires proches du seuil doivent
    être revues par un humain.
-   Vérifier les exemples positifs et négatifs dans chaque domaine.
-   Le Cross-Encoder sert à produire des **pseudo-labels** ou une
    pré-annotation ; il ne remplace pas une vérité terrain humaine.
-   Éviter d'entraîner et de tester BERT-mini uniquement sur des labels
    automatiques non vérifiés : le modèle étudiant pourrait simplement
    reproduire les erreurs du Cross-Encoder.

Exemple de stratégie de contrôle :

  Score du Cross-Encoder    Action
  ------------------------- --------------------------------
  Score clairement élevé    Candidat positif à vérifier
  Score clairement faible   Candidat négatif à vérifier
  Score intermédiaire       Annotation humaine prioritaire

Les seuils exacts doivent être déterminés expérimentalement sur des
exemples annotés.

### 8.4 Découpage du dataset

Après validation des labels, créer :

``` text
train.csv
validation.csv
test.csv
```

Un découpage de départ possible est 70 % / 15 % / 15 %. Il faut éviter
les fuites de données : les paires d'une même question ne doivent pas
être dispersées entre train et test. Selon l'objectif expérimental, il
peut aussi être utile de grouper par document.

------------------------------------------------------------------------

## 9. Entraînement de BERT-mini sur Kaggle GPU

L'entraînement peut être effectué dans un notebook Kaggle avec
l'accélérateur GPU activé.

### Vérifier le GPU

``` python
import torch

print("GPU disponible :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))
```

### Modèle de classification

Le checkpoint envisagé est `prajjwal1/bert-mini`, avec deux classes :

-   `0` : chunk non pertinent ;
-   `1` : chunk pertinent.

Exemple de chargement :

``` python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "prajjwal1/bert-mini"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)
```

Le tokenizer reçoit la paire question/chunk. Le modèle apprend à prédire
l'étiquette à partir des exemples annotés.

### Métriques à calculer

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Matrice de confusion

Choisir le seuil de décision sur l'ensemble de validation. Évaluer le
jeu de test après avoir fixé les paramètres.

> **Langue du corpus :** `prajjwal1/bert-mini` est un checkpoint
> principalement anglophone. Si les questions et les chunks sont en
> français ou multilingues, vérifier son adéquation et comparer avec un
> modèle multilingue adapté. Le choix du modèle doit suivre la langue
> réelle du corpus.

### Export du modèle

Après entraînement, sauvegarder :

-   les poids du modèle ;
-   la configuration ;
-   le tokenizer ;
-   le seuil retenu ;
-   les informations et métriques de l'expérience.

Exemple :

``` python
model.save_pretrained("/kaggle/working/bert-mini-relerag")
tokenizer.save_pretrained("/kaggle/working/bert-mini-relerag")
```

Le dossier exporté pourra ensuite être téléchargé depuis Kaggle et placé
dans `models/bert-mini-relerag/` dans le dépôt local, si sa taille et
les règles du dépôt le permettent.

------------------------------------------------------------------------

## 10. Intégration du filtre dans ReleRAG

Modules cibles à ajouter ou compléter :

``` text
src/
├── classifier/
│   └── relevance_filter.py
└── rag/
    ├── baseline.py
    └── relerag.py
```

### `relevance_filter.py`

Responsabilités :

-   charger le modèle BERT-mini et le tokenizer ;
-   charger le seuil de classification ;
-   calculer la probabilité ou le score de la classe pertinente ;
-   conserver les chunks qui dépassent le seuil ;
-   retourner les chunks conservés avec leurs scores.

### `baseline.py`

Pipeline de référence sans classifieur :

``` text
Question → FAISS Top-K → Contexte récupéré → LLM → Réponse
```

### `relerag.py`

Pipeline avec filtrage :

``` text
Question → FAISS Top-K → BERT-mini → Chunks conservés → LLM → Réponse
```

Si aucun chunk n'est retenu, le système doit signaler que le contexte
est insuffisant au lieu de générer une réponse présentée comme fiable
sans preuve documentaire.

------------------------------------------------------------------------

## 11. Évaluation du projet

Comparer deux configurations :

  Étape                Baseline RAG   ReleRAG
  -------------------- -------------- ---------
  Retrieval FAISS      Oui            Oui
  Filtre BERT-mini     Non            Oui
  Génération par LLM   Oui            Oui

Utiliser les mêmes questions, le même corpus, le même LLM, le même
prompt et les mêmes paramètres de génération autant que possible.

### Mesures

1.  **Qualité de classification** : précision, rappel, F1-score et
    matrice de confusion.
2.  **Faithfulness** : la réponse est-elle soutenue par les chunks
    fournis ?
3.  **Relevance** : la réponse répond-elle à la question ?
4.  **Completeness** : la réponse couvre-t-elle les éléments nécessaires
    ?
5.  **Filtering rate** : quelle proportion de chunks a été éliminée ?
6.  **Latency** : quel temps supplémentaire le filtre ajoute-t-il ?

Une première évaluation sur 20 questions peut servir de test pilote.
Pour une conclusion plus robuste, augmenter le nombre de questions et
inclure les différents domaines du corpus.

**Attention :** un taux de filtrage élevé n'est pas nécessairement un
bon résultat. Le filtre doit éliminer le bruit sans supprimer les
preuves utiles.

------------------------------------------------------------------------

## 12. Collaboration GitHub

Le dépôt GitHub permet aux membres de l'équipe de partager le code, de
proposer des corrections et de travailler sur des branches.

### Cloner le projet

``` bash
git clone <URL_DU_DEPOT>
cd ReleRAG
```

### Créer une branche personnelle

Chaque membre doit travailler sur sa propre branche :

``` bash
git checkout -b feature/nom-de-la-tache
```

Exemples :

``` bash
git checkout -b feature/stackoverflow-import
git checkout -b feature/bert-mini-training
git checkout -b feature/rag-integration
```

### Enregistrer et envoyer les changements

``` bash
git add .
git commit -m "Add Stack Overflow data conversion"
git push -u origin feature/stackoverflow-import
```

Ensuite, ouvrir une **Pull Request** sur GitHub. Les autres membres
peuvent examiner le code, commenter et proposer des corrections avant la
fusion dans `main`.

### Mettre à jour sa branche principale

``` bash
git checkout main
git pull origin main
```

Puis retourner sur sa branche et intégrer les changements :

``` bash
git checkout feature/nom-de-la-tache
git merge main
```

### Bonnes pratiques d'équipe

-   Ne pas travailler directement tous ensemble sur `main`.
-   Faire des commits petits et descriptifs.
-   Ne pas pousser les mots de passe, tokens API ou fichiers `.env`.
-   Documenter les nouvelles fonctions et les changements
    d'architecture.
-   Ouvrir une Pull Request pour les modifications importantes.
-   Vérifier que le projet fonctionne avant de fusionner.

### Fichiers volumineux et données

Éviter de pousser dans Git les datasets volumineux, les index FAISS
volumineux, les checkpoints de modèles et les fichiers temporaires.
Utiliser les mécanismes de partage adaptés (Kaggle Datasets, stockage
partagé, Git LFS si approprié) et documenter comment récupérer les
artefacts.

Exemple de `.gitignore` à adapter :

``` gitignore
# Python
__pycache__/
*.py[cod]
.venv/
venv/

# Secrets
.env
.env.*

# Jupyter
.ipynb_checkpoints/

# Données brutes et exports volumineux
data/raw/*
data/indexes/*
models/

# Fichiers temporaires
*.log
.DS_Store
Thumbs.db
```

Si un fichier de données doit être versionné pour les tests, créer une
petite donnée d'exemple anonymisée et documentée plutôt que de pousser
tout le corpus brut.

------------------------------------------------------------------------

## 13. Répartition du travail suggérée

  -----------------------------------------------------------------------
  Rôle                                Responsabilités principales
  ----------------------------------- -----------------------------------
  Membre 1 --- Corpus et retrieval    Collecte arXiv, Stack Overflow et
                                      documentations ; extraction,
                                      nettoyage, chunking, embeddings,
                                      FAISS et retriever.

  Membre 2 --- Dataset et classifieur Préparation des questions,
                                      génération des candidats,
                                      annotation/validation des labels,
                                      entraînement BERT-mini et
                                      métriques.

  Membre 3 --- Intégration et         Intégration du filtre, pipelines
  évaluation                          baseline/ReleRAG, tests,
                                      comparaison des réponses et
                                      visualisation des résultats.
  -----------------------------------------------------------------------

Les règles d'annotation, la validation des exemples et l'analyse finale
doivent être réalisées collectivement.

------------------------------------------------------------------------

## 14. État du projet et prochaines étapes

L'arborescence actuelle montre déjà des modules de collecte, de
prétraitement, de retrieval ainsi qu'un notebook de préparation du
dataset. Les étapes suivantes doivent être vérifiées et complétées selon
l'état réel du code :

-   [ ] Vérifier les formats de `documents.jsonl`, `chunks.jsonl` et
    `chunks_cleaned.jsonl`.
-   [ ] Télécharger manuellement l'export Stack Overflow depuis Stack
    Exchange Data Explorer.
-   [ ] Vérifier la conversion Stack Overflow et le nettoyage HTML.
-   [ ] Construire et tester l'index FAISS.
-   [ ] Tester `retriever.py` sur plusieurs questions.
-   [ ] Générer les candidats avec le Top-K FAISS.
-   [ ] Pré-annoter avec le Cross-Encoder et contrôler les labels.
-   [ ] Créer les ensembles train/validation/test sans fuite de données.
-   [ ] Entraîner et évaluer BERT-mini sur Kaggle GPU.
-   [ ] Exporter le modèle et l'intégrer dans `relevance_filter.py`.
-   [ ] Finaliser les pipelines `baseline.py` et `relerag.py`.
-   [ ] Réaliser l'évaluation comparative.

------------------------------------------------------------------------

## 15. Références utiles

-   Stack Exchange Data Explorer :
    https://data.stackexchange.com/stackoverflow/query/new
-   arXiv : https://arxiv.org/
-   Sentence Transformers : https://www.sbert.net/
-   FAISS : https://github.com/facebookresearch/faiss
-   Hugging Face Transformers :
    https://huggingface.co/docs/transformers/
-   Cross-Encoder utilisé pour la pré-annotation :
    https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2
-   BERT-mini envisagé : https://huggingface.co/prajjwal1/bert-mini

------------------------------------------------------------------------

## Licence et attribution des données

Le code du projet et les données collectées peuvent être soumis à des
conditions de licence différentes. Avant de partager publiquement un
dataset, vérifier les licences et conditions d'utilisation propres à
chaque source. Pour Stack Overflow / Stack Exchange, conserver les
références d'origine et respecter les obligations d'attribution et de
partage applicables au contenu réutilisé.
