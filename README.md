# ragbench

**Banc d'évaluation RAG on-premise : comparer des configurations entre elles sur des chiffres qu'on a le droit de croire.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?logo=uv&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17_+_pgvector-4169E1?logo=postgresql&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?logo=streamlit&logoColor=white)
![LiteLLM](https://img.shields.io/badge/LiteLLM-service_central-000000)

| Je veux… | Lire |
|---|---|
| Apprendre à évaluer un RAG et à décider | [docs/EVALUER-SANS-SE-TROMPER.md](docs/EVALUER-SANS-SE-TROMPER.md) |
| Lancer une première campagne | [Démarrage](#démarrage) |
| Évaluer mes propres documents | [docs/PREREQUIS.md](docs/PREREQUIS.md), puis [docs/BRANCHER-SES-DONNEES.md](docs/BRANCHER-SES-DONNEES.md) |
| Voir les mesures faites et leur lecture | [docs/METHODOLOGIE.md](docs/METHODOLOGIE.md) |
| Comprendre un mot | [docs/GLOSSAIRE.md](docs/GLOSSAIRE.md) |

**Deux branches, même code.** `main` (celle-ci) explique le banc sur un corpus public, avec
les mesures faites et leur lecture : c'est là qu'on apprend.
[`outil`](https://github.com/floSa/RAG-Eval-Bench/tree/outil) est la version à prendre pour
régler un RAG sur ses propres documents : sans ces résultats, avec le mode d'emploi en premier.

---

## Ce que fait le projet

Évaluer un RAG, ce n'est pas produire un score. C'est pouvoir répondre à « cette
modification a-t-elle amélioré quelque chose, et où ça casse-t-il ? » Trois exigences en
découlent, et elles structurent tout le projet.

1. **Attribuer la faute.** Un score global ne dit pas s'il faut changer le retriever ou
   le prompt. Le banc mesure les trois étages séparément — retrieval, génération, bout
   en bout — et sait dire lequel est en cause.
2. **Trancher statistiquement.** Sur 200 questions, deux points d'écart sont du bruit.
   Toute comparaison passe par un test **apparié** avec intervalle de confiance, jamais
   par deux moyennes mises côte à côte.
3. **Se méfier des juges.** Un juge LLM non confronté à une référence ne produit pas une
   métrique, il produit une opinion. Le banc le calibre contre la vérité terrain et
   publie son κ de Cohen.

Une campagne ne fait **aucun appel vers Internet** : corpus local, modèles servis par le
service LLM central (dépôt `LLM-Service`). Les statistiques d'usage de Ragas, DeepEval et
Streamlit sont coupées. Seul le téléchargement du corpus public sort de la machine.

Le banc fait tourner **son propre RAG**, réglé par fichier : on change un réglage, on mesure
l'effet. Pour noter une application RAG **déjà existante** en appelant ses adresses HTTP,
c'est un autre projet : [RAG-Evaluation](https://github.com/floSa/RAG-Evaluation).

---

## Architecture

| Composant | Rôle |
|---|---|
| `configs/*.yml` | Configurations de pipeline et matrices d'expérience, versionnées |
| `src/ragbench/rag/` | Le pipeline **évalué** : découpage, recherche, génération |
| `src/ragbench/evaluators/` | Les sept évaluateurs, dont trois sans modèle (`ir`, `answer`, `nuggets`) |
| `src/ragbench/runner/` | Exécution des campagnes, comparaison, calibration |
| `src/ragbench/ui/` | Tableau de bord Streamlit |
| PostgreSQL + pgvector | Corpus, embeddings, runs, prédictions, scores, annotations |
| `llm-central` | Service LLM central (LiteLLM), externe au projet |

Tout passe par une **API OpenAI-compatible**. C'est la décision qui porte le reste :
LiteLLM, Ollama et vLLM l'exposent, et tous les frameworks d'évaluation acceptent un
`base_url` custom. Un seul point d'entrée suffit donc pour brancher n'importe quel
framework sur n'importe quel moteur.

```mermaid
flowchart LR
  subgraph Configuration
    cfg[configs/*.yml<br/>hash + index_hash]
  end
  subgraph Execution
    run[campagne] --> preds[(predictions)]
  end
  subgraph Mesure
    preds --> ev[7 evaluateurs] --> sc[(scores)]
  end
  subgraph Lecture
    sc --> cmp[compare / calibrate]
    sc --> dash[tableau de bord]
  end
  cfg --> run
  run --> pg[(pgvector)]
  run -.->|OpenAI-compatible| llm[llm-central]
  ev -.->|OpenAI-compatible| llm
```

Changer `top_k` ou le prompt **ne réindexe pas** le corpus : l'index ne dépend que du
découpage et du modèle d'embedding.

Détail complet dans [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Démarrage

**Prérequis** : Docker, `uv`, et le service LLM central (dépôt `LLM-Service`) démarré. Il
fournit l'API sur `http://127.0.0.1:8080/v1`, le réseau Docker `llm-net` et les modèles
`chat` (Qwen3.5-4B) et `embed` (bge-m3).

```bash
cp .env.example .env
docker compose up -d db
uv sync --extra ui
~/mes_projets/Projet-IA/LLM-Service/service/scripts/cle.sh creer rag-eval-bench \
  --dans "$PWD/.env" --noms LLM_BASE_URL,LLM_API_KEY --hote
uv run ragbench db init
uv run ragbench doctor
```

`cle.sh` crée la clé propre du projet et l'écrit dans `.env`, non suivi par git (procédure :
`LLM-Service/documentation/brancher-une-application.md`).

`doctor` doit afficher PostgreSQL, l'extension `vector` et la liste des modèles. Le lancer
avant toute campagne.

Première campagne :

```bash
mkdir -p data/raw
curl -sSL -o data/raw/corpus.json https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/corpus.json
curl -sSL -o data/raw/MultiHopRAG.json https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/MultiHopRAG.json
uv run ragbench dataset load multihop-rag --sample 200 --test 200
uv run ragbench run configs/baseline.yml --dataset multihop-rag
uv run ragbench runs
uv run ragbench eval run 1
uv run ragbench show 1
```

`--sample` donne les questions pour régler, `--test` celles qu'on garde pour conclure.

| Accès | URL | Lancement |
|---|---|---|
| Tableau de bord | <http://localhost:8502> | `docker compose up -d ui` |
| PostgreSQL | `localhost:5432` | `docker compose up -d db` |
| Service LLM central | <http://127.0.0.1:8080/v1> | démarré depuis `LLM-Service` |

---

## Configuration

Deux niveaux, et la distinction est structurante : ce qui est dans `.env` ne doit
**jamais** changer un résultat d'évaluation ; ce qui change un résultat vit dans
`configs/*.yml` et entre dans le hash de la configuration.

### Infrastructure — `.env`

| Variable | Défaut | Effet |
|---|---|---|
| `DB_HOST` | `localhost` | Hôte PostgreSQL. `db` depuis un conteneur |
| `DB_PORT` | `5432` | Port PostgreSQL |
| `DB_USER` / `DB_PASSWORD` | `postgres` / `postgres` | Identifiants. À changer hors usage local |
| `DB_NAME` | `ragbench` | Base cible, créée par `ragbench db init` |
| `LLM_BASE_URL` | `http://127.0.0.1:8080/v1` | Endpoint OpenAI-compatible. `http://llm-central:8080/v1` dans `llm-net` |
| `LLM_API_KEY` | *(vide)* | **Obligatoire** : clé propre `rag-eval-bench` (`LLM-Service/service/scripts/cle.sh creer`), jamais la clé maîtresse. Dans `.env` uniquement |
| `LLM_CONCURRENCY` | `4` | Appels LLM simultanés. Demander plus que le service central n'absorbe ne fait que remplir sa file |
| `LLM_TIMEOUT_S` | `180` | Délai d'expiration par appel |
| `LLM_MAX_RETRIES` | `3` | Tentatives avant échec, avec repli exponentiel |

### Pipeline — `configs/*.yml`

Extrait de [configs/baseline.yml](configs/baseline.yml) ; chaque champ est documenté
dans [config.py](src/ragbench/config.py).

| Section | Paramètres clés |
|---|---|
| `chunking` | `strategy`, `chunk_size` (en **caractères**), `chunk_overlap`, `header_fields`, `header_scope` |
| `retrieval` | `mode` (`dense`/`lexical`/`hybrid`), `top_k`, `fetch_k`, `max_per_document`, `rerank`, `query_rewrite` |
| `generation` | `prompt_template`, `temperature`, `max_tokens`, `allow_abstain`, `thinking` |
| `models` | `generator`, `embedder`, `judge`, `verifier` |

Une matrice d'expérience déclare une `base` et des `variants` fusionnés en profondeur :

```bash
uv run ragbench config matrix configs/experiments/retrieval.yml
uv run ragbench run configs/experiments/retrieval.yml --matrix --dataset multihop-rag
```

---

## Commandes

| Commande | Rôle |
|---|---|
| `ragbench doctor` | Base, extension et modèles disponibles |
| `ragbench db init` / `db stats` | Créer le schéma / compter le contenu |
| `ragbench dataset load <nom> --sample N --test M` | Charger un corpus et répartir ses questions |
| `ragbench config show <fichier>` / `config matrix <fichier>` | Empreinte et avertissements / développer une matrice |
| `ragbench run <config> --dataset <nom> [--matrix] [--split test]` | Exécuter une campagne |
| `ragbench runs` | Derniers runs, avec leur numéro et leur statut |
| `ragbench eval run <id> [-e <évaluateur>]` | Noter un run |
| `ragbench show <id>` | Métriques d'un run avec intervalles de confiance |
| `ragbench compare <A> <B> [--metric …] [--marge 0.05]` | Test apparié et conclusion |
| `ragbench report [runs…]` / `leaderboard` | Tableaux de plusieurs runs |
| `ragbench calibrate <id> [--reference human]` | Confronter un juge à la vérité terrain ou à une personne |
| `ragbench diagnose recall-curve <config>` | La recherche plafonne-t-elle à cause de `top_k` ? |
| `ragbench diagnose compare <A> <B>` | Comparer la recherche seule, sans génération |

Options utiles de `eval run` : `-o max_samples=40` pour borner le coût,
`-o judge=gemma-4-e4b` pour noter avec un autre juge (scores rangés sous
`évaluateur@juge`). Avant de croire un juge :
`uv run python scripts/epreuve_du_juge.py --juge gemma-4-e4b`.

---

## Résultats de référence

MultiHop-RAG, 200 questions stratifiées, `gemma4:e4b` + `nomic-embed-text` (mesures historiques, avant le passage au service central). Détail et
méthode dans [docs/METHODOLOGIE.md](docs/METHODOLOGIE.md).

> **Note du 24/12/2026.** Ces chiffres datent d'avant les corrections de décembre et
> d'autres modèles : ils ne se comparent pas à un run d'aujourd'hui. Ce qui tient et ce qui
> est à remesurer : [METHODOLOGIE, note du 24/12/2026](docs/METHODOLOGIE.md#note-du-24122026--ce-que-valent-ces-chiffres).

| Question | Réponse | Statut |
|---|---|---|
| Quel mode de recherche ? | **Hybride RRF** : recall@3 +0.098 vs dense | p < 0.001 |
| Le dense bat-il le lexical ? | **Non** — le lexical le bat de +0.062 | p = 0.010 |
| Le reranking LLM paie-t-il ? | **Non** : −0.001, pour 5× le coût | p = 0.959 |
| L'en-tête contextuel sert-il ? | **Oui** : +0.102 de justesse | p < 0.001 |
| Quel prompt ? | **`decompose`** : +0.096, sans perdre l'abstention | p = 0.001 |
| Le RAG bat-il le modèle seul ? | **Non démontrable** : IC95 [−0.034, +0.107] | p = 0.425 |

Le diagnostic de fond : `nugget_full_coverage = 0.0395`. Sur **4 % des questions
seulement**, tous les faits nécessaires sont présents dans les passages remontés. Régler
le prompt ne servira à rien tant que la couverture factuelle est à ce niveau.

---

## Tests

```bash
uv run pytest -m "not regression"
```

Sans autre réglage, les tests unitaires tournent sans base ni carte graphique, et les
campagnes entières (vraie base, faux modèle) sont ignorées. Pour les lancer aussi :

```bash
docker run -d --rm --name ragbench-test -p 127.0.0.1:55432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg17
RAGBENCH_TEST_DB_PORT=55432 uv run pytest -m "not regression"
docker stop ragbench-test
```

`tests/test_regression.py` vérifie un vrai run : `RAGBENCH_BASELINE_RUN=18 uv run pytest
tests/test_regression.py`. Il échoue quand la **borne basse** de l'intervalle passe sous un
plancher. Ces planchers datent des anciens modèles : à relever après une nouvelle référence.

---

## Structure du projet

```text
.
├── configs/                       # configurations et matrices d'expérience (versionnées)
│   ├── baseline.yml               #   référence
│   ├── mes-essais.yml             #   à modifier, pour ses propres données
│   └── experiments/               #   une matrice par question posée
├── docker/Dockerfile              # image unique : ui et runner
├── docker-compose.yml             # db + ui + runner (+ llm-net externe)
├── docs/                          # documentation détaillée
├── exemples/mes-donnees/          # 12 documents et 60 questions fictifs, en français
├── scripts/                       # épreuve du juge, étalonnage
├── src/ragbench/
│   ├── config.py                  # PipelineConfig : hash, index_hash, avertissements
│   ├── settings.py                # infrastructure — jamais dans le hash
│   ├── llm.py                     # accès aux modèles, OpenAI-compatible
│   ├── db.py + schema.sql         # accès Postgres et schéma
│   ├── stats.py                   # bootstrap, permutation, Holm, équivalence, kappa
│   ├── cli.py                     # interface en ligne de commande
│   ├── rag/                       # le pipeline ÉVALUÉ
│   │   ├── chunking.py            #   fixed / recursive / sentence / document
│   │   ├── ingest.py              #   index de corpus + en-tête contextuel
│   │   ├── retrieve.py            #   dense / lexical / hybride RRF / rerank
│   │   ├── generate.py            #   templates versionnés, dont closed_book
│   │   └── pipeline.py            #   question -> passages -> réponse
│   ├── datasets/                  # mes-donnees (dossier), multihop_rag, hotpotqa
│   ├── evaluators/                # native.* + adaptateurs ragas / deepeval
│   ├── runner/                    # campaign, evaluate, compare, calibrate
│   └── ui/                        # tableau de bord Streamlit
└── tests/                         # unitaires, campagnes entières, non-régression
```

---

## Dépannage

| Problème | Cause | Solution |
|---|---|---|
| `vector type not found in the database` | L'extension pgvector n'est pas créée | `uv run ragbench db init` |
| `doctor` : inférence ko | `llm-net` absent, service central arrêté ou clé `LLM_API_KEY` absente/fausse (401) | Démarrer `LLM-Service` ; vérifier `.env` |
| Réponses vides, sans erreur | Le budget `max_tokens` est consommé par le raisonnement du modèle | Le client coupe la réflexion par défaut (`enable_thinking=False`) ; si `thinking: true`, relever `max_tokens` |
| Recherche lexicale sans résultat | Question composée uniquement de mots-outils | Comportement normal : la requête ne produit aucun lexème |
| `modele(s) non servi(s)` | La configuration demande un modèle absent du service | Choisir parmi les modèles listés, ou `-o judge=…` pour un juge |
| « documents ont changé » | L'index a été bâti sur une version précédente du corpus | `ragbench index <config> --dataset <nom> --force` |
| Run en statut `failed` | Plus de 5 % de questions en panne | Réparer le service, relancer la campagne |
| Évaluateur `indisponible` dans `eval list` | Extra non installé | `uv sync --extra ragas` ou `--extra deepeval` — la raison exacte est affichée |
| Campagne très lente | Le service central sérialise les appels | Ajuster `LLM_CONCURRENCY` |
| Ragas expire | Beaucoup d'appels de jugement par question | `-o max_samples=…` |

---

## Licences & composants

| Composant | Rôle | Licence |
|---|---|---|
| PostgreSQL 17 | Base de données | PostgreSQL License |
| pgvector | Recherche vectorielle (client Python) | MIT |
| psycopg 3 | Accès PostgreSQL | **LGPL-3.0-only** |
| LiteLLM / LLM-Service | Service d'inférence central | MIT |
| openai (client Python) | Accès aux modèles | Apache-2.0 |
| pydantic | Validation des configurations | MIT |
| typer / rich | Interface en ligne de commande | MIT |
| Streamlit | Tableau de bord | Apache-2.0 |
| pandas | Manipulation de tableaux | BSD-3-Clause |
| numpy | Calcul numérique | BSD-3-Clause (composants embarqués MIT / Zlib / CC0 / 0BSD) |
| httpx | Client HTTP | BSD-3-Clause |
| tenacity | Politique de réessai | Apache-2.0 |
| PyYAML | Lecture des configurations | MIT |
| Ragas | Framework d'évaluation RAG | Apache-2.0 |
| DeepEval | Framework d'évaluation avec seuils | Apache-2.0 |
| scipy / scikit-learn | Extra `stats` (optionnel) | BSD-3-Clause |
| pytest | Tests | MIT |
| MultiHop-RAG | Corpus principal | ODC-BY |
| HotpotQA | Second corpus | CC BY-SA 4.0 |
| **Ce projet** | Code applicatif | MIT — Copyright (c) 2026 floSa |

`psycopg` est sous **LGPL-3.0**, une licence copyleft faible : sans conséquence pour un
usage interne, à prendre en compte en cas de redistribution du logiciel.

Texte complet : [LICENSE](LICENSE).

---

## Documentation détaillée

| Document | Contenu |
|---|---|
| [docs/EVALUER-SANS-SE-TROMPER.md](docs/EVALUER-SANS-SE-TROMPER.md) | Les huit décisions d'une évaluation, dans l'ordre |
| [docs/GLOSSAIRE.md](docs/GLOSSAIRE.md) | Chaque terme en français simple |
| [docs/PREREQUIS.md](docs/PREREQUIS.md) | Ce qu'il faut réunir avant de commencer |
| [docs/BRANCHER-SES-DONNEES.md](docs/BRANCHER-SES-DONNEES.md) | Charger ses documents, construire la vérité terrain |
| [docs/METHODOLOGIE.md](docs/METHODOLOGIE.md) | Métriques, statistiques et résultats publiés |
| [docs/JUGES.md](docs/JUGES.md) | Ce qui a été mesuré sur les juges |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Services, flux, schéma, décisions, limites |
| [docs/CADRAGE.md](docs/CADRAGE.md) | Objectifs, périmètre, feuille de route |
| [docs/ETAT-DE-L-ART.md](docs/ETAT-DE-L-ART.md) | Veille arrêtée au 28/09/2026 |
