# Architecture — ragbench

Le COMMENT. Le POURQUOI est dans [CADRAGE.md](CADRAGE.md), la méthode de mesure dans
[METHODOLOGIE.md](METHODOLOGIE.md).

## 1. Vue d'ensemble

Le banc est une application Python en src-layout, adossée à PostgreSQL/pgvector pour le
stockage et à un serveur d'inférence externe pour les modèles. Elle s'utilise en ligne
de commande (`ragbench`) pour tout ce qui est long, et par un tableau de bord Streamlit
pour tout ce qui est lecture.

Le flux principal : une **configuration** YAML est hashée, exécutée sur un jeu de
questions pour produire des **prédictions**, puis ces prédictions sont notées par un ou
plusieurs **évaluateurs** qui écrivent des **scores**. Comparaison et tableau de bord ne
lisent que les scores.

La séparation exécution / évaluation est structurante : on peut rejouer une évaluation
sur d'anciens runs quand on ajoute un framework, sans reconsommer le GPU pour regénérer
les réponses.

---

## 2. Services

| Service | Image / Build | Port interne | Port hôte | Rôle |
|---|---|---|---|---|
| `db` | `pgvector/pgvector:pg17` | 5432 | **5432** | Corpus, embeddings, runs, prédictions, scores, annotations |
| `ui` | build `docker/Dockerfile` | 8501 | **8502** | Tableau de bord Streamlit |
| `runner` | build `docker/Dockerfile` | — | — | Exécution de campagnes. Profil `jobs`, pas un service permanent |
| `llm-central` | *externe* (dépôt `LLM-Service`, LiteLLM) | 8080 | 8080 | Génération, embeddings, jugement |

`ui` et `runner` partagent **la même image** : deux points d'entrée sur le même code.
Deux images divergeraient tôt ou tard, et le tableau de bord afficherait des résultats
que le runner ne saurait plus reproduire.

Le service `db` est lancé avec des réglages relevés par rapport aux valeurs par défaut de
PostgreSQL — une campagne écrit des dizaines de milliers de lignes et lit des vecteurs en
parcours exact :

```
-c shared_buffers=512MB -c work_mem=64MB -c max_parallel_workers_per_gather=4
```

Les deux ports hôte n'écoutent que sur `127.0.0.1` : ni la base ni le tableau de bord ne
sont visibles depuis le réseau local.

---

## 3. Stack technologique

| Couche | Technologie |
|---|---|
| Langage, paquets | Python 3.12, uv (`pyproject.toml` + `uv.lock`) |
| Base de données | PostgreSQL 17 + pgvector, accès par psycopg 3 |
| Client d'inférence | openai 2.x |
| Configuration, commandes | pydantic, typer, rich |
| Interface | Streamlit |
| Évaluation externe (extras) | Ragas, DeepEval |
| Tests, lint | pytest, ruff |

Les versions exactes sont dans `uv.lock`.

---

## 4. Flux de bout en bout

1. Une configuration YAML est chargée et validée en `PipelineConfig`, puis **hashée**.
2. L'index de corpus correspondant est réutilisé s'il existe, construit sinon —
   découpage, en-tête contextuel, embeddings, écriture dans `chunks`.
3. Un `run` est créé, portant ses avertissements méthodologiques figés.
4. N workers, chacun avec **sa propre connexion Postgres**, tirent les questions d'une
   file : recherche, puis génération. Les prédictions sont écrites par lots de 10.
5. Les évaluateurs sont appliqués aux prédictions dans une seconde passe et écrivent
   dans `scores`.
6. Comparaison, calibration et tableau de bord lisent `scores`.

```mermaid
flowchart TD
  subgraph Config
    yml[configs/*.yml] --> cfg[PipelineConfig<br/>hash + index_hash]
  end
  subgraph Execution
    cfg --> idx[ensure_index]
    idx --> chunks[(chunks<br/>+ embeddings)]
    cfg --> camp[run_campaign]
    chunks --> camp
    camp --> preds[(predictions)]
  end
  subgraph Mesure
    preds --> ev[evaluators]
    ev --> scores[(scores)]
  end
  subgraph Lecture
    scores --> cmp[compare<br/>test apparie]
    scores --> cal[calibrate<br/>kappa]
    scores --> ui[tableau de bord]
  end
  camp -.->|OpenAI-compatible| llm[llm-central]
  ev -.->|OpenAI-compatible| llm
```

Scénario détaillé d'une question, en mode dense avec plafond par document :

```mermaid
sequenceDiagram
  participant W as Worker
  participant O as llm-central
  participant P as pgvector
  W->>O: embeddings(question)
  O-->>W: vecteur 1024
  W->>P: parcours exact, fetch_k=20 chunks
  P-->>W: 20 candidats
  W->>W: plafond 2 chunks/document, troncature a top_k
  W->>O: chat(prompt + passages numerotes)
  O-->>W: reponse
  W->>P: INSERT prediction (contextes, reponse, tokens, latence)
```

---

## 5. Réseaux, volumes et schéma

| Réseau | Services | Rôle |
|---|---|---|
| `app-network` | `db`, `ui`, `runner` | Réseau interne du projet |
| `llm-net` | `ui`, `runner` (+ `llm-central`) | **External** — créé par `LLM-Service`. Un seul propriétaire évite les conflits de labels entre composes. |

| Volume | Monté par | Contenu |
|---|---|---|
| `pgdata` | `db` | Données PostgreSQL, persistées entre recréations |
| `./data` | `runner` | Fichiers bruts téléchargés (`data/raw/`, non versionné) |
| `./configs` | `runner` | Matrices d'expérience, versionnées |

Le schéma est dans [schema.sql](../src/ragbench/schema.sql). Quatre tables portent
l'essentiel de la conception :

| Table | Clé de conception |
|---|---|
| `corpus_indexes` | Identifiée par `(dataset, index_hash)` où `index_hash = f(découpage, embedder)`. C'est ce qui évite de réindexer pour un changement de `top_k`. |
| `runs` | Porte la **provenance** : empreinte du corpus, version des prompts, modèles réellement servis. `compare` avertit quand elle diffère entre deux runs. |
| `scores` | Porte une colonne **`evaluator`**. La même métrique notée par Ragas, par DeepEval et par un évaluateur maison donne trois lignes comparables. Mesurer leur désaccord est l'objet du projet. |
| `annotations` | Porte une colonne **`annotator`** : `human` pour l'annotation manuelle, `ground_truth` pour les valeurs dérivées des réponses gold. Les deux cohabitent et se comparent. |

Quand un juge est imposé à l'évaluation (`-o judge=…`), les scores sont stockés sous
`évaluateur@juge`. Sans cette qualification, une seconde passe avec un autre juge
écraserait la première — et on perdrait précisément l'information cherchée.

---

## 6. Décisions d'architecture

- **Accès aux modèles derrière une API OpenAI-compatible** **plutôt que** par l'API
  native de chaque moteur, **parce que** Ollama et vLLM l'exposent tous deux et que tous
  les frameworks d'évaluation acceptent un `base_url` custom : un seul point d'entrée
  suffit, sans adaptateur maison ni appel externe.
  *Réflexion* : `chat` (Qwen3.5) raisonne par défaut. Le client la coupe sur chaque
  requête via `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`
  (`thinking: true` dans la configuration la réactive ; le raisonnement est lu dans
  `message.reasoning_content`). Même réglage injecté pour le client Ragas
  ([llm.py](../src/ragbench/llm.py)). Mesures historiques sur Ollama : 499 tokens avec
  raisonnement contre 7 sans.

- **SQL nu plutôt qu'un ORM**, **parce que** les requêtes de recherche sont la variable
  expérimentale principale du projet : on veut pouvoir les lire et les modifier sans
  médiation. *Limite* : pas d'outil de migration ; `schema.sql` est
  idempotent et rejoué à chaque campagne.

- **Une connexion Postgres par worker** **plutôt qu'**une connexion partagée, **parce
  qu'**une connexion psycopg n'est pas sûre en usage entrelacé : un worker qui attend le
  LLM pendant qu'un autre exécute une requête sur la même connexion finit par corrompre
  l'état de transaction. *Limite* : quelques connexions de plus, coût négligeable devant
  celui d'un run faussé.

- **Prédictions écrites par lots au fil de l'eau** **plutôt qu'**en fin de campagne,
  **parce qu'**une campagne dure des dizaines de minutes et que tout garder en mémoire
  transforme n'importe quelle interruption en perte totale.

- **Découpage en caractères et non en tokens**, **parce qu'**un découpage en tokens
  serait lié au tokenizer d'un modèle donné, ce qui rendrait deux runs sur deux
  générateurs différents non comparables au niveau du corpus. *Repère* : environ
  4 caractères par token en anglais.

- **Fusion hybride par Reciprocal Rank Fusion** **plutôt qu'**une somme pondérée de
  scores, **parce que** le score dense (cosinus, borné à [0,1]) et le score lexical
  (`ts_rank_cd`, non borné) ne sont pas sur la même échelle : les additionner
  laisserait l'échelle décider du poids. RRF ne regarde que les rangs, donc rien à
  calibrer.

- **Plugins d'évaluation en tolérance de panne** : un framework dont l'import échoue est
  désactivé avec sa raison dans `ragbench eval list`, jamais fatal. **Parce que** leurs
  contraintes de version entrent régulièrement en conflit — exiger qu'elles soient
  toutes satisfaites rendrait le banc ininstallable. Cas réel : Ragas importe
  `langchain_community.chat_models.vertexai`, retiré à partir de langchain-community
  0.4, d'où le pin `<0.4` documenté dans `pyproject.toml`.

- **Pas d'index ANN sur les embeddings**, parcours exact. Détail et limite dans
  [CADRAGE.md](CADRAGE.md#6-décisions).

---

## 7. Sécurité

Le banc est un outil local mono-utilisateur. Il n'expose ni authentification, ni
autorisation, ni chiffrement — et n'est pas destiné à être exposé sur un réseau.

| Durcissement | État | Effet |
|---|---|---|
| Aucun appel réseau sortant à l'exécution | ✅ | Le corpus et les réponses ne quittent pas la machine |
| `.env` hors du suivi git | ✅ | Il contenait les identifiants de la base ; retiré du suivi en phase 0 |
| Secrets applicatifs | ✅ | Aucun : `LLM_API_KEY` (clé propre de l'application sur le service central) vit dans `.env`, non suivi par git ; `.env.example` ne contient aucun secret |
| Réseau `llm-net` en `external` | ✅ | Un seul compose propriétaire du réseau |
| Authentification sur le tableau de bord | ❌ | Aucune. Le port 8502 n'écoute que sur la machine |
| Mot de passe PostgreSQL | partiel | `postgres`/`postgres` par défaut. Le port est fermé au réseau ; à changer pour tout autre usage |
| Statistiques d'usage de Ragas, DeepEval, Streamlit | ✅ coupées | Ragas et DeepEval écrivaient à deux adresses externes à chaque évaluation. Vérifié le 24/12/2026 en interceptant les résolutions de noms : aucune |

Le seul flux sortant identifié est le **téléchargement des corpus** depuis Hugging Face,
opération explicite et ponctuelle (`curl` documenté dans le README), pas un appel
automatique.

---

## 8. Limites connues & pistes

| Aspect | Limitation / État | Recommandation |
|---|---|---|
| Recherche vectorielle | Parcours exact, sans index ANN | Tient jusqu'à ~10⁵ chunks. Au-delà, ajouter un index HNSW par dimension et mesurer la perte de recall induite |
| Boucle d'événements | Les appels Postgres sont synchrones dans des workers async ; ils bloquent brièvement la boucle | Sans effet à cette échelle (~30-80 ms). Passer à `psycopg.AsyncConnection` si le corpus grossit |
| Juges LLM | Non reproductibles, même à température 0 avec graine — voir [JUGES.md](JUGES.md) | Les métriques déterministes restent la référence. Répéter les passes de jugement pour estimer la variance |
| `native.erag` | Utilité nulle à tous les rangs sur un corpus multi-hop : la méthode suppose qu'un document seul suffise | Réserver eRAG au QA à un seul saut. `native.nuggets` répond à la même question sans cette hypothèse |
| Couverture des juges | `llama3.2:3b` ne produit aucun score pour `contextual_precision` et `contextual_recall` (schémas JSON trop profonds) | Publié avec une couverture de 0. Provisionner un juge plus capable, ou un vérificateur NLI dédié |
| Validation humaine | L'onglet *Annotation* enregistre les notes d'une personne, `calibrate --reference human` les confronte au juge | À faire sur une centaine de réponses avant de croire une métrique de fidélité |
| Mémoire de la carte | Chat et embeddings tiennent sur environ 4 Go ; un autre gros usage de la carte fait échouer la campagne | Surveiller `nvidia-smi` ; un run à plus de 5 % de pannes est marqué `failed` |
| Observabilité | Aucune trace OpenTelemetry | Phoenix ou Langfuse en self-hosted, prévu en phase 4 |
| Rôle `verifier` | Déclaré dans la configuration, utilisé par aucun code | Le retirer changerait toutes les empreintes : laissé en place |
