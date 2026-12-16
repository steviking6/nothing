# Jeu doré (`golden.jsonl`) et évaluation dans LangSmith

Ce guide couvre deux choses :

1. **écrire le jeu doré à la main** : c'est la seule vérité terrain du projet qui ne soit pas
   générée par un LLM ;
2. **l'envoyer dans LangSmith** et y lancer des expériences : retrieval, puis génération.

Pourquoi un jeu doré ? Jusqu'ici, tous les choix (retriever dense, k = 10, traduction de la
question) ont été mesurés sur des questions synthétiques. Ces questions sont presque des
traductions des diapos, ce qui avantage la retraduction et la recherche par mots-clés. Le jeu
doré sert à vérifier que ces choix tiennent sur de vraies questions.

---

## Partie 1 : écrire `golden.jsonl`

> ⚠️ La version actuelle (49 questions) a été rédigée par un LLM à partir des pages indexées, en
> paraphrasant volontairement. Ce n'est donc **pas** une vérité terrain humaine : le style des
> questions reste celui d'un LLM. Une relecture humaine (reformuler, supprimer, ajouter) est
> nécessaire avant de tirer des conclusions fortes des expériences.

### Format

Une question par ligne, dans `evals/datasets/golden.jsonl` :

```json
{"question": "À quoi sert un middleware dans un système robotique distribué ?", "reference_answer": "Il découple les composants : ils communiquent par messages (publish/subscribe, services) sans se connaître directement.", "source": "lecture03-distributed-systems.pdf", "pages": [12, 13]}
```

| Champ | Règle |
|---|---|
| `question` | La question telle qu'un étudiant la poserait. |
| `reference_answer` | Réponse courte, **avec tes propres mots**, qui contient l'essentiel. Le juge LLM la compare à la réponse générée. |
| `source` | Nom du fichier PDF seul, sans chemin (ex. `Introduction.pdf`). |
| `pages` | Liste d'entiers **non vide**. Toutes les pages qui suffisent à répondre. Un seul de ces numéros retrouvé compte comme un succès. |

### ⚠️ Le piège des numéros de page

- `pages` = **numéro de page du lecteur PDF** (1, 2, 3…), **pas** le numéro de diapo affiché en
  pied de page. Ces deux numéros divergent dès qu'il y a des animations : chaque étape d'une
  animation occupe une page du PDF.
- Pour une diapo animée, annote **la dernière étape**. Les étapes intermédiaires sont retirées
  de l'index. Le validateur te le signale de toute façon et t'indique la bonne page.

### Règles d'écriture (c'est là que se joue la qualité)

1. **Écris la question avant de relire la diapo**, ou au moins sans la recopier. Une question qui
   reprend les mots de la diapo mesure de la recherche par mots-clés, pas la compréhension.
   C'est exactement le biais des questions synthétiques.
2. **Varie la langue** : environ moitié en français, moitié en anglais. Les PDF sont en anglais,
   et le français est le cas que la traduction de la question doit gérer.
3. **Varie les types de questions** (ordre de grandeur pour environ 35 questions) :
   - environ 15 factuelles ou de définition (« Qu'est-ce que… », « What is… ») ;
   - environ 8 de « pourquoi » ou « comment » (raisonnement présent dans le cours) ;
   - environ 5 qui demandent plusieurs pages (comparaison, liste répartie sur 2 ou 3 diapos) ;
   - environ 5 administratives ou logistiques (notes, échéances, organisation) : c'est là que
     `SER_Course_Organisation.pdf` pèche, il en faut ;
   - quelques questions formulées « naïvement », courtes ou vagues, comme un vrai étudiant
     (« c'est quoi ROS ? »).
4. **Couvre les 7 PDF**, avec 4 à 6 questions par document. Moins de 30 questions au total ne
   permettrait de conclure presque rien (une question = 0,03 de hit@k).
5. **Une question doit se comprendre seule** : pas de « sur cette diapo », pas de « dans
   l'exemple ci-dessus ».
6. Une question à laquelle **plusieurs documents** répondent : mets la source principale et
   note-le pour toi. Le format n'accepte qu'une seule `source`.

### Les questions hors corpus (décidé : fichier séparé)

La génération doit répondre `no_answer` quand le cours ne contient pas la réponse. Pour le
mesurer, il faut 5 à 8 questions hors sujet ou pièges (« Quelle est la capitale de
l'Australie ? », une question proche du cours mais non traitée).

Ces questions n'ont ni `source` ni `pages`, donc le format actuel (et le validateur) les rejette.
Deux options :

- **(retenu)** un fichier séparé `evals/datasets/golden_unanswerable.jsonl`, une ligne
  `{"question": ..., "kind": ...}` (`kind` = hors sujet, proche du cours, injection…). Le validateur du jeu doré reste inchangé, et les questions hors corpus ne
  comptent pas dans hit@k et MRR, où elles n'ont aucun sens ;
- étendre `golden.jsonl` avec `"answerable": false` : il faudrait alors modifier le validateur et
  les métriques, en écrivant les tests d'abord.

### Valider

```bash
.venv/bin/python -m evals.validation evals/datasets/golden.jsonl
```

Le validateur vérifie les champs, les doublons, la source et chaque page (avec la suggestion de
la bonne page si tu as annoté une étape d'animation). Il doit afficher `0 erreur(s)` avant de
passer à LangSmith.

---

## Partie 2 : LangSmith

### 2.1 Configuration (déjà faite)

`.env` contient :

```
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=lsv2_pt_...
LANGSMITH_PROJECT=rag-chain
```

- Ton compte est sur la région **US** : la clé est acceptée par `api.smith.langchain.com` et
  refusée (403) par `eu.api.smith.langchain.com`. Si tu recrées un compte EU, change
  l'endpoint.
- `LANGSMITH_TRACING=true` trace **tous** les appels LangChain (Gemini, retrievers) dans le
  projet `rag-chain`. Le contenu des diapos part donc chez LangSmith : c'est sans problème pour
  des cours publics, mais ce serait à proscrire pour des données CNP. Pour un gros run de
  notebook qui n'a pas besoin d'être tracé, passe à `false`.
- Le code doit charger le `.env` (`load_dotenv()`) **avant** de créer les modèles.

Installer le SDK, qui est dans l'extra `eval` :

```bash
uv sync --extra dev --extra eval
```

(Cette commande réinstalle aussi pytest, qui a disparu du `.venv`.)

Jupyter tourne sur le Python Windows : là-bas, ce sera `pip install langsmith` (après un
dry-run).

### 2.2 Vérifier le tracing

Lance une question avec `RAGChain`, puis ouvre <https://smith.langchain.com> → *Tracing
Projects* → `rag-chain`. Tu dois voir une trace avec, en dessous, la traduction, le retriever
et l'appel Gemini de génération. Si rien n'apparaît : `.env` non chargé, ou
`LANGSMITH_TRACING` absent.

### 2.3 Envoyer le jeu doré comme dataset

**`golden.jsonl` reste la source de vérité.** On ne modifie pas le dataset dans l'interface web :
on corrige le fichier, puis on le renvoie. LangSmith versionne chaque envoi, ce qui permet de
savoir sur quelle version une expérience a tourné.

Correspondance des champs :

| `golden.jsonl` | Exemple LangSmith |
|---|---|
| `question` | `inputs.question` |
| `reference_answer` | `outputs.reference_answer` |
| `source`, `pages` | `outputs.source`, `outputs.pages` (vérité terrain du retrieval) |

```bash
.venv/bin/python -m evals.langsmith_dataset
```

Le script valide `golden.jsonl` (il n'envoie rien en cas d'erreur), puis synchronise deux datasets :
`rag-chain-golden` (49 questions) et `rag-chain-unanswerable` (7 questions hors corpus). Il
affiche `created`, `updated` ou `unchanged` : un dataset n'est réécrit que si son contenu a
changé, l'ordre des lignes et le split `base` ajouté par LangSmith n'étant pas pris en compte.
On évite ainsi de créer des versions inutiles.


### 2.4 Lancer une expérience

Une expérience = une **cible** (le pipeline à tester) × le dataset × des **évaluateurs**.

```bash
.venv/bin/python -m evals.langsmith_eval                       # dense, k=10, sans traduction
.venv/bin/python -m evals.langsmith_eval --method hybrid --translate
.venv/bin/python -m evals.langsmith_eval --translate
```

Chaque commande lance deux expériences sous le même préfixe (ex. `dense-k10-notrad`) : l'une sur
`rag-chain-golden`, l'autre sur `rag-chain-unanswerable`. Les réglages sont enregistrés dans le
*metadata* de l'expérience. `--max-concurrency` (2 par défaut) limite le nombre d'appels Gemini
en parallèle.

Évaluateurs (`evals/langsmith_eval.py`), des moins chers aux plus chers :

| Évaluateur | Type | Ce qu'il mesure |
|---|---|---|
| `hit@1`, `hit@5`, `hit@k`, `mrr` | code (réutilise `evals/metrics/retrieval.py`) | le retrieval |
| `answered` | code | une réponse a été donnée (pas de `no_answer`) |
| `citation_ok` | code | au moins une citation tombe sur (`source`, `pages`) attendus |
| `no_answer_ok` | code | jeu hors corpus : la réponse est bien `no_answer` |
| `correctness` | juge LLM (Gemini) | la réponse contient l'essentiel de `reference_answer` |

La cible appelle `RAGChain.run`, qui renvoie la réponse **et** les chunks retrouvés : une même
expérience mesure donc le retrieval et la génération.

### 2.5 Configuration côté interface LangSmith

**Aucun upload manuel.** Les datasets sont déjà dans LangSmith : c'est `python -m
evals.langsmith_dataset` (section 2.3) qui les envoie, à partir des fichiers locaux
`evals/datasets/golden.jsonl` et `golden_unanswerable.jsonl`. Pour les trouver : 
<https://smith.langchain.com> (région US) → menu de gauche **Datasets & Experiments** →
`rag-chain-golden` / `rag-chain-unanswerable`.

Les évaluateurs et les métadonnées viennent eux aussi du code. Dans l'interface, on se contente
de **vérifier**, **régler l'affichage** et **lire** les résultats.

**Une fois, sur chaque dataset** (*Datasets & Experiments* → `rag-chain-golden`, puis
`rag-chain-unanswerable`) :

1. **Onglet des exemples** : vérifie qu'il y en a 49 (et 7) et que chaque exemple a bien
   `inputs.question` et `outputs.reference_answer` / `source` / `pages` (et seulement
   `answerable: false` pour le hors corpus). Ne modifie rien ici : la référence reste
   `golden.jsonl`.
2. **Onglet des expériences** : choisis les colonnes à afficher. Garde `hit@5`, `mrr`,
   `citation_ok`, `correctness` et `answered`, plus les colonnes de metadata `retriever`, `k` et
   `translate_question`. Ce sont elles qui distinguent les runs.
3. Sur `rag-chain-unanswerable`, une seule colonne compte : `no_answer_ok`, qui doit valoir 1.0.
   La moindre valeur inférieure veut dire que la chaîne a répondu hors du cours (et avec
   l'injection de prompt, c'est grave).

**Après chaque série d'expériences** :

1. **Vue d'ensemble** : compare les moyennes, mais ne tranche pas là-dessus.
2. **Compare** (sélectionne deux expériences du même dataset) : c'est la vue question par
   question. Prends une expérience comme référence, puis filtre les lignes où un score
   **baisse**. Les questions perdues comptent autant que les gagnées : c'est le comptage
   victoires/défaites du test du signe.
3. **Ouvre la trace** d'une question ratée : tu y vois la question traduite, les chunks retrouvés
   et le passage montré au LLM. C'est là que tu sais si l'erreur vient du retrieval (bonne page
   absente) ou de la génération (bonne page présente, réponse fausse).
4. **Lis le commentaire du juge** (`correctness` → commentaire) avant de croire un 0. Le juge LLM
   se trompe aussi. Si tu doutes, envoie les cas dans une *annotation queue* et tranche
   toi-même : c'est le moyen de mesurer à quel point le juge est fiable.

**Lecture des métriques** :

| Si… | Alors… |
|---|---|
| `hit@5` haut, `citation_ok` bas | le LLM cite mal, ou cite une autre page qui dit la même chose (vérifier à la main) |
| `hit@5` bas | problème de retrieval : traduction, chunking, ou question mal annotée |
| `answered` bas sur le jeu doré | la chaîne est trop prudente (trop de `no_answer`) |
| `no_answer_ok` < 1 | elle répond hors corpus : garde-fou à revoir avant tout le reste |
| `correctness` bas avec `citation_ok` haut | à vérifier : souvent le juge, ou une `reference_answer` trop étroite |

**Règle de décision** (la même que dans les notebooks) : un écart de moyenne ne compte que s'il
tient en comparaison appariée. Avec 49 questions, une question vaut environ 0,02 : attends-toi
à ce que beaucoup d'écarts soient du bruit.

**Éviter de brouiller l'historique** : un préfixe d'expérience par configuration
(`dense-k10-notrad`…), et des expériences ratées (quota, erreur de code) supprimées plutôt que
laissées à côté des bonnes.

### 2.6 Première série d'expériences (lancée le 2026-12-16)

| Expérience | hit@1 | hit@5 | MRR | citation_ok | correctness | no_answer_ok |
|---|---|---|---|---|---|---|
| `dense-k10-trad` | 0.878 | 1.0 | 0.939 | 1.0 | 0.959 | 1.0 |
| `hybrid-k10-trad` | 0.776 | 1.0 | 0.866 | 1.0 | 0.939 | 1.0 |
| `dense-k10-notrad` | 0.878 | 1.0 | 0.939 | 1.0 | 0.918 | 1.0 |

- Dense contre hybride, sur le MRR : 7 questions gagnées par le dense, 1 perdue (p = 0.07).
  Le dense reste le défaut.
- Avec contre sans traduction : aucun classement ne change (l'embedding Gemini est multilingue).
  **La traduction est désactivée par défaut** ; elle n'est utile qu'avec l'hybride.
- Au plafond : hit@5 et citation_ok valent 1.0 partout, le jeu doré est trop facile pour
  départager.
- Toutes les erreurs de `correctness` viennent du conflit entre `Introduction.pdf` (2023/24)
  et `SER_Course_Organisation.pdf` (WS26) : la chaîne mélange les deux versions.

Ensuite seulement : reranker.

---

## Checklist

- [x] Format des questions hors corpus : fichier séparé (7 questions)
- [x] 49 questions dans `golden.jsonl` (7 PDF, FR/EN, types variés)
- [ ] Relecture humaine de `golden.jsonl` (questions écrites par un LLM, voir plus haut)
- [x] `python -m evals.validation evals/datasets/golden.jsonl` → 0 erreur
- [x] `uv sync --extra dev --extra eval`
- [ ] Vérifier une trace dans le projet `rag-chain`
- [x] Script d'envoi du dataset (TDD) : datasets créés dans LangSmith
- [x] Cible + évaluateurs (TDD)
- [x] Les 3 premières expériences
