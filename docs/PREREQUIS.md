# Prérequis

Ce qu'il faut réunir avant d'évaluer un RAG avec ce banc. Une page, à lire avant tout le
reste.

- La démarche complète, pas à pas : [BRANCHER-SES-DONNEES.md](BRANCHER-SES-DONNEES.md).
- Le sens des termes : [GLOSSAIRE.md](GLOSSAIRE.md).

---

## 1. Ce que le banc évalue

- Le banc évalue **son propre pipeline** : découpage, indexation, recherche, génération.
- Il **ne se branche pas** sur un RAG existant pour noter ses réponses.
- Pour évaluer un autre RAG, il faut le **reproduire** sous forme de configuration
  (`configs/*.yml`).
- L'import des réponses d'un RAG externe n'existe pas encore. Il est prévu.

---

## 2. Les données à fournir

| Élément | Statut | Ce qu'il permet de mesurer | Sans lui |
|---|---|---|---|
| **Documents** (identifiant, titre, texte, métadonnées) | Obligatoire | Tout | Rien ne tourne |
| **Questions** | Obligatoire | Tout | Rien ne tourne |
| **Réponse de référence courte** par question | Fortement recommandé | `contains`, `em`, `token_f1` et calibration des juges | Il ne reste que des juges LLM non calibrables |
| **Passage attendu** (`gold_evidence`) | Recommandé | `recall@k`, `nDCG@k`, `mrr` : l'échec vient-il de la recherche ou de la génération ? | Les deux causes restent indiscernables |
| **Questions sans réponse** (20 à 30 %) | Recommandé | Le rejet correct : savoir dire « je ne sais pas » | L'abstention n'est jamais mesurée |
| **Type de question** (`question_type`) | Optionnel | Échantillon stratifié, analyse par type | Tout est regroupé |

Précisions :

- Une liste `gold_evidence` **vide** signifie « question sans réponse dans le corpus ».
- Un corpus sans vérité terrain de recherche doit le déclarer :
  `metadata["has_gold_evidence"] = False`.
- Les réponses de référence doivent rester **courtes**. `contains` compte faux une
  réponse correcte donnée sous forme abrégée.
- Le format exact est décrit dans [BRANCHER-SES-DONNEES.md](BRANCHER-SES-DONNEES.md#1-charger-vos-documents-et-vos-questions).

---

## 3. Les questions et l'annotation

- **Volume** : environ 50 questions pour voir un écart de 20 points, 230 pour 10 points
  ([le calcul](EVALUER-SANS-SE-TROMPER.md#3-compter-les-questions-nécessaires)).
- **Deux paquets** : un pour régler, un gardé pour conclure.
- **20 à 30 % de questions sans réponse** : des questions écrites à partir des documents ont
  toutes une réponse, et l'abstention ne serait jamais mesurée.
- **Une personne** pour noter une centaine de réponses dans l'onglet *Annotation*, si un juge
  doit servir. Un grand modèle externe peut aussi servir d'étalon, **jamais sur des données
  sensibles** : c'est un appel sortant.

Comment construire ces questions : [BRANCHER-SES-DONNEES.md](BRANCHER-SES-DONNEES.md#2-construire-la-vérité-terrain--létape-quon-ne-peut-pas-sauter).

---

## 4. L'infrastructure

- **Python 3.12** et **uv**.
- **PostgreSQL 17 avec pgvector**, fourni par `docker compose up -d db`.
- **Un serveur de modèles à API OpenAI-compatible** (le service LLM central `LLM-Service` : alias `chat`, `embed`, `rerank`), avec :
  - un modèle de génération ;
  - un modèle d'embedding ;
  - un modèle juge, de préférence d'une autre famille que le générateur.
- **Un GPU** n'est pas obligatoire, mais une campagne sur CPU est très lente.
- **Aucun appel sortant** : les documents ne quittent pas la machine.

Vérification avant toute campagne :

```bash
uv run ragbench doctor
```

---

## 5. Liste de contrôle avant de lancer

- [ ] Les documents ont un identifiant stable.
- [ ] Assez de questions pour l'écart cherché, en deux paquets, avec une réponse de référence courte.
- [ ] 20 à 30 % de questions sans réponse, avec `gold_evidence` vide.
- [ ] Les passages attendus sont renseignés, ou `has_gold_evidence = False` est déclaré.
- [ ] La fonctionnalité à tester s'active par configuration.
- [ ] `ragbench doctor` ne signale aucune erreur.
- [ ] Un expert est disponible pour relire une centaine de jugements.
