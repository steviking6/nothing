# RAG Chain

![Python 3.11 à 3.14](https://img.shields.io/badge/Python-3.11%20%E2%80%93%203.14-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-API-4285F4?logo=googlegemini&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

API de questions-réponses sur des PDF : des supports de cours fournis en démonstration (robotique et génie
logiciel), ou les documents que chaque utilisateur importe.
Chaque réponse cite le fichier et la page dont elle vient. Si les documents ne contiennent pas l'information,
l'API le dit au lieu d'inventer.

**Sommaire** : [Fonctionnalités](#fonctionnalités) · [Architecture](#architecture) ·
[Démarrage rapide](#démarrage-rapide) · [API](#api) · [Configuration](#configuration) ·
[Évaluation](#évaluation) · [Développement](#développement) · [Limites connues](#limites-connues)

## Fonctionnalités

- **Réponses sourcées** : les citations (fichier, page) viennent des métadonnées des passages, jamais du texte du LLM.
- **Refus de répondre hors corpus** : sans citation valide, la réponse devient « Je ne sais pas ».
- **Questions multilingues** : la réponse est rédigée dans la langue de la question, même si le cours est en anglais.
- **Sources contradictoires** : le LLM reçoit la date de chaque PDF, avec la consigne de suivre le plus récent.
- **Import de PDF** : chaque client importe, interroge et supprime ses propres documents, invisibles pour les autres.
- **Slides ou document** : le type du PDF est détecté. Les étapes d'animation ne sont retirées que des slides.
- **Tableaux, figures et scans** : Gemini lit les pages concernées. Les tableaux sont conservés en HTML.
- **API protégée** : une clé par client, une limite par minute et une limite globale sur 24 h.

## Architecture

```mermaid
flowchart LR
    subgraph Démarrage
        PDF[PDF de cours] --> L[Chargement<br/>PyMuPDF] --> C[Nettoyage<br/>animations, pages périmées]
        C --> S[Découpage<br/>1500 / 200 caractères] --> E[Embeddings<br/>Gemini] --> V[(Index en mémoire)]
    end
    subgraph Requête
        Q[POST /ask] --> A[Clé et limites] --> R[Recherche dense<br/>k = 10] --> G[Génération<br/>Gemini] --> O[Réponse + citations]
    end
    V --> R
```

Le corpus de démonstration compte 7 PDF, soit 178 pages indexées et 182 passages.

### PDF importés

```mermaid
flowchart LR
    U[POST /documents] --> T{Slides ?}
    T -->|oui| D[Retrait des étapes<br/>d'animation] --> P{Contenu<br/>de la page}
    T -->|non| P
    P -->|texte| X[PyMuPDF]
    P -->|tableau, figure, scan| G[Lecture de l'image<br/>par Gemini]
    X --> B[(Index persistant<br/>par client)]
    G --> B
```

L'index sépare ce qui sert à **chercher** de ce qui sert à **répondre**. Un tableau est retrouvé grâce à son résumé et à
ses libellés, puis transmis en HTML au LLM, avec l'image de la page d'origine. Ses chiffres sont comparés au texte du PDF :
un écart est corrigé quand l'extraction exacte est disponible, sinon signalé dans `warnings`.

### Organisation du code

| Dossier | Rôle |
|---|---|
| `src/rag_chain/library/` | PDF importés : stockage SQLite, imports en arrière-plan, isolation par client |
| `src/rag_chain/indexing/` | Chargement, nettoyage, découpage, embeddings et index |
| `src/rag_chain/retrieval/` | Recherche dense (par défaut) ou hybride dense + BM25, traduction facultative |
| `src/rag_chain/generation/` | Prompt, sortie structurée et contrôle des citations |
| `src/rag_chain/api/` | Application FastAPI, authentification et limites |
| `src/rag_chain/config/` | Réglages validés et valeurs par défaut |
| `evals/` | Jeux de questions, métriques et expériences |
| `notebooks/` | Comparaisons qui ont conduit aux choix techniques |

## Démarrage rapide

Prérequis : [uv](https://docs.astral.sh/uv/) et une [clé d'API Gemini](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/steviking6/nothing.git
cd nothing
uv sync --python 3.12
cp .env.example .env
```

Python 3.15 n'est pas encore pris en charge : une dépendance (`onnxruntime`) n'y est pas disponible.

Génère une clé d'accès à l'API :

```bash
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Puis complète `.env` :

```ini
GOOGLE_API_KEY=<clé Gemini>
RAG_API_KEYS=moi:<clé générée>
LANGSMITH_TRACING=false   # true seulement avec une clé LangSmith
```

Lance le serveur :

```bash
uv run uvicorn rag_chain.api.app:app --port 8000
```

L'index est construit à chaque démarrage : le serveur répond une fois qu'il est prêt.

### Avec Docker

```bash
docker build -t rag-chain .
docker run --rm -p 8000:8000 --env-file .env -v rag-library:/app/data/library rag-chain
```

Le volume `rag-library` conserve les PDF importés.

## API

| Route | Accès | Rôle |
|---|---|---|
| `POST /ask` | en-tête `X-API-Key` | Pose une question |
| `POST /documents?name=…` | en-tête `X-API-Key` | Importe un PDF |
| `GET /documents`, `GET /documents/{id}` | en-tête `X-API-Key` | Suit les imports |
| `DELETE /documents/{id}` | en-tête `X-API-Key` | Supprime un document et son index |
| `GET /health` | public | Indique si l'index est prêt |
| `GET /docs` | public | Documentation interactive |

```bash
curl http://localhost:8000/ask \
  -H "X-API-Key: <clé générée>" \
  -H "Content-Type: application/json" \
  -d '{"question": "À quoi sert un middleware en robotique ?"}'
```

```json
{
  "answer": "Un middleware est une couche logicielle qui permet aux composants d'une même application distribuée de communiquer entre eux ainsi qu'à différentes applications de communiquer. […]",
  "answerable": true,
  "citations": [
    {"source": "lecture03-distributed-systems.pdf", "page": 14},
    {"source": "lecture03-distributed-systems.pdf", "page": 12},
    {"source": "lecture04-tools-for-robot-software-development.pdf", "page": 20}
  ]
}
```

`answerable` vaut `false` et `citations` est vide quand les documents ne contiennent pas la réponse.

### Interroger tes propres PDF

```bash
# 1. Importer : la réponse est immédiate, la lecture continue en arrière-plan
curl "http://localhost:8000/documents?name=rapport.pdf" \
  -H "X-API-Key: <clé générée>" -H "Content-Type: application/pdf" \
  --data-binary @rapport.pdf

# 2. Attendre que "status" passe de "processing" à "ready"
curl http://localhost:8000/documents -H "X-API-Key: <clé générée>"

# 3. Poser une question sur ses documents
curl http://localhost:8000/ask \
  -H "X-API-Key: <clé générée>" -H "Content-Type: application/json" \
  -d '{"question": "Quel est le total du tableau 2 ?", "corpus": "mine"}'
```

Sans `corpus`, ou avec `"demo"`, la question porte sur les cours fournis. Limites par défaut : 20 Mo et 200 pages par PDF,
20 documents par client, 100 pages à lire comme images par PDF.

### Codes d'erreur

| Code | Signification |
|---|---|
| `401` | Clé absente ou invalide |
| `404` | Document introuvable |
| `409` | Document déjà importé, nombre maximal atteint, ou aucun document prêt pour `"corpus": "mine"` |
| `413` | Fichier trop lourd |
| `422` | Question vide ou de plus de 2 000 caractères, ou PDF illisible, protégé ou trop long |
| `429` | Limite atteinte ; `Retry-After` donne l'attente en secondes |
| `503` | Service indisponible (erreur de Gemini, par exemple) |

## Configuration

| Variable | Défaut | Rôle |
|---|---|---|
| `GOOGLE_API_KEY` | obligatoire | Embeddings et génération |
| `RAG_API_KEYS` | obligatoire | Clés des clients : `nom:clé,nom:clé`, 32 caractères minimum par clé |
| `RAG_RATE_LIMIT_PER_MINUTE` | `10` | Requêtes par client et par minute |
| `RAG_RATE_LIMIT_PER_DAY` | `500` | Requêtes sur 24 h, tous clients confondus |
| `RAG_PDF_DIR` | `data/raw` | Dossier des PDF de démonstration |
| `RAG_LIBRARY_DIR` | `data/library` | Dossier persistant des PDF importés |
| `RAG_VISUAL_PAGES_PER_DAY` | `300` | Pages lues comme images sur 24 h, tous clients confondus |
| `LANGSMITH_*` | voir `.env.example` | Traces et évaluation (facultatif) |

Les réglages du RAG (découpage, nombre de passages, modèles) sont dans
[`settings.py`](src/rag_chain/config/settings.py).

**Remplacer les cours de démonstration** : place tes PDF dans `RAG_PDF_DIR`, puis redémarre. Vérifie alors deux réglages
propres au corpus actuel : `excluded_pages` (pages périmées) et `overlay_coverage` (détection des animations).

## Évaluation

### Cours de démonstration

Dernière mesure (27 décembre 2026, un seul passage), avec la configuration par défaut :

| Métrique | Score | Ce qu'elle mesure |
|---|---|---|
| hit@1 | 0,939 | La bonne page est en tête |
| hit@5 | 1,000 | La bonne page est dans les 5 premiers passages |
| MRR | 0,969 | Rang moyen de la bonne page |
| Citations correctes | 1,000 | La source attendue est citée |
| Exactitude | 0,980 (48/49) | Réponse jugée correcte par un LLM |
| Refus hors corpus | 7/7 | Aucune réponse inventée |

**À lire avec prudence** : les 49 questions de référence ont été écrites par un LLM et attendent une relecture
humaine. Le score maximal sur hit@5 suggère que le jeu est trop facile.

### Tableaux, figures et scans

28 questions dont la réponse est dans un tableau, une figure ou un scan, sur 8 PDF (4 cours, 2 articles, un barème fiscal
et 4 pages d'un rapport scannées), un seul passage :

| Configuration | Réponses correctes | hit@1 | MRR |
|---|---|---|---|
| Texte seul | 15/28 | 0,500 | 0,661 |
| **Avec lecture des visuels** | **28/28** | 0,857 | 0,920 |

Sur 29 questions ordinaires posées aux mêmes cours, le résultat reste stable (27/29 avec le texte seul, 28/29 avec les
visuels). Ces questions ont elles aussi été écrites par un LLM, à partir de l'image des pages. Les 16 qui portent sur les
cours sont dans `evals/datasets/golden_visual.jsonl`.

### Choix techniques

| Choix | Alternatives comparées | Détails |
|---|---|---|
| PyMuPDF | PyPDF | [Notebook 01](notebooks/01_pdf_loading.ipynb) |
| Découpage récursif 1500 / 200 | Page entière, tokens, sémantique, par LLM, *late chunking* | [Notebook 03](notebooks/03_chunking_eval.ipynb) |
| Recherche dense | MMR, hybride dense + BM25, multi-requêtes | [Notebook 04](notebooks/04_retrieval_eval.ipynb) |

### Relancer l'évaluation

Il faut un compte LangSmith configuré dans `.env`. Ces commandes consomment du quota Gemini.

```bash
uv sync --python 3.12 --extra dev --extra eval
uv run python -m evals.validation evals/datasets/golden.jsonl   # vérifie le jeu de questions
uv run python -m evals.langsmith_dataset                        # envoie les jeux
uv run python -m evals.langsmith_eval --method dense --k 10     # lance l'expérience
```

Pour les questions visuelles, LangSmith n'est pas nécessaire :

```bash
uv run python -m evals.visual_eval
```

La méthode est décrite dans [`docs/golden-et-langsmith.md`](docs/golden-et-langsmith.md).

## Développement

```bash
uv sync --python 3.12 --extra dev --extra eval
uv run python -m pytest
```

Les tests utilisent des modèles factices : ils ne demandent ni clé ni accès à Gemini.

## Limites connues

- **Index de démonstration non persistant** : il est recalculé à chaque démarrage, ce qui consomme du quota d'embeddings.
- **Une seule instance** : les compteurs de requêtes sont en mémoire et l'index des PDF importés est un fichier SQLite.
- **Contradictions** : la date utilisée est celle de création du PDF. Un ancien document réexporté paraît donc récent.
- **Tableaux sans traits ni légende** : ils ne sont pas repérés. Leur texte est indexé, mais pas leur structure.
- **Chiffres des tableaux** : deux valeurs exactes interverties par le modèle ne sont pas détectées. Dans un scan, aucun
  contrôle n'est possible.
- **Visuels des cours de démonstration** : ils ne sont pas lus. Seuls les PDF importés le sont.
