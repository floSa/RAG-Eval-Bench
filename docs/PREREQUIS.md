# Prérequis

Ce qu'il faut réunir avant d'évaluer un RAG avec ce banc. Une page, à lire avant tout le
reste.

- La démarche complète, pas à pas : [BRANCHER-SES-DONNEES.md](BRANCHER-SES-DONNEES.md).
- Le sens des termes : [GLOSSAIRE.md](GLOSSAIRE.md).

---

## 1. Ce que le banc évalue

- Le banc évalue **son propre pipeline** : découpage, indexation, recherche, génération.
- Il **ne se branche pas** sur un RAG existant. Pour noter une application déjà en service
  en appelant ses adresses HTTP : [RAG-Evaluation](https://github.com/floSa/RAG-Evaluation).

---

## 2. Les données à fournir

| Élément | Statut | Ce qu'il permet de mesurer | Sans lui |
|---|---|---|---|
| **Documents** en `.md` ou `.txt` (convertir les PDF et Word avant) | Obligatoire | Tout | Rien ne tourne |
| **Questions** | Obligatoire | Tout | Rien ne tourne |
| **Réponse de référence courte** par question | Fortement recommandé | `contains`, `em`, `token_f1` et calibration des juges | Il ne reste que des juges LLM non calibrables |
| **Passage attendu** (colonnes `document` et `fait`) | Recommandé | `recall@k`, `nDCG@k`, `mrr` : l'échec vient-il de la recherche ou de la génération ? | Les deux causes restent indiscernables |
| **Questions sans réponse** (20 à 30 %) | Recommandé | Le rejet correct : savoir dire « je ne sais pas » | L'abstention n'est jamais mesurée |
| **Type de question** (colonne `type`) | Optionnel | Échantillon stratifié, analyse par type | Tout est regroupé |

Précisions :

- Une question **sans document** signifie « le corpus ne contient pas la réponse ».
- Si aucune question n'a de document, le banc ne note pas la recherche.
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

- [ ] Les documents sont en `.md` ou `.txt`, et gardent le même nom de fichier.
- [ ] Assez de questions pour l'écart cherché, en deux paquets, avec une réponse de référence courte.
- [ ] 20 à 30 % de questions sans réponse, colonne `document` vide.
- [ ] Le document attendu est renseigné pour les autres questions.
- [ ] La fonctionnalité à tester s'active par configuration.
- [ ] `ragbench doctor` ne signale aucune erreur.
- [ ] Un expert est disponible pour relire une centaine de jugements.
