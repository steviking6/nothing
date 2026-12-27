# RAG Chain

![Python 3.11 à 3.14](https://img.shields.io/badge/Python-3.11%20%E2%80%93%203.14-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-API-4285F4?logo=googlegemini&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

API de questions-réponses sur des supports de cours en PDF (robotique et génie logiciel).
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
- **PDF de présentation** : les étapes d'animation des diapos sont dédupliquées avant l'indexation.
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

Le corpus actuel compte 7 PDF, soit 178 pages indexées et 182 passages.

| Dossier | Rôle |
|---|---|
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
docker run --rm -p 8000:8000 --env-file .env rag-chain
```

## API

| Route | Accès | Rôle |
|---|---|---|
| `POST /ask` | en-tête `X-API-Key` | Pose une question |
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

| Code | Signification |
|---|---|
| `401` | Clé absente ou invalide |
| `422` | Question vide ou de plus de 2 000 caractères |
| `429` | Limite atteinte ; `Retry-After` donne l'attente en secondes |
| `503` | Service indisponible (erreur de Gemini, par exemple) |

## Configuration

| Variable | Défaut | Rôle |
|---|---|---|
| `GOOGLE_API_KEY` | obligatoire | Embeddings et génération |
| `RAG_API_KEYS` | obligatoire | Clés des clients : `nom:clé,nom:clé`, 32 caractères minimum par clé |
| `RAG_RATE_LIMIT_PER_MINUTE` | `10` | Requêtes par client et par minute |
| `RAG_RATE_LIMIT_PER_DAY` | `500` | Requêtes sur 24 h, tous clients confondus |
| `RAG_PDF_DIR` | `data/raw` | Dossier des PDF à indexer |
| `LANGSMITH_*` | voir `.env.example` | Traces et évaluation (facultatif) |

Les réglages du RAG (découpage, nombre de passages, modèles) sont dans
[`settings.py`](src/rag_chain/config/settings.py).

**Utiliser tes propres PDF** : place-les dans le dossier `RAG_PDF_DIR`, puis redémarre. Vérifie alors deux réglages
propres au corpus actuel : `excluded_pages` (pages périmées) et `overlay_coverage` (détection des animations).

## Évaluation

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

La méthode est décrite dans [`docs/golden-et-langsmith.md`](docs/golden-et-langsmith.md).

## Développement

```bash
uv sync --python 3.12 --extra dev --extra eval
uv run python -m pytest
```

Les tests utilisent des modèles factices : ils ne demandent ni clé ni accès à Gemini.

## Limites connues

- **Index non persistant** : il est recalculé à chaque démarrage, ce qui consomme du quota d'embeddings.
- **Une seule instance** : les compteurs de requêtes sont en mémoire. Ils repartent de zéro au redémarrage et ne sont
  pas partagés entre plusieurs instances.
- **Contradictions** : la date utilisée est celle de création du PDF. Un ancien cours réexporté paraît donc récent.
- **Texte seulement** : le contenu des images et des schémas n'est pas indexé.
