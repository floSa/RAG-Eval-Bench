# Brancher ses propres données

Ce banc est livré avec MultiHop-RAG en démonstration. Ce document explique comment le
faire tourner sur **vos** documents et **vos** questions.

Il y a deux marches, et la seconde est celle qu'on sous-estime :

1. **Ranger vos documents et vos questions** dans un dossier. Aucun code à écrire.
2. **Construire une vérité terrain** : sans elle, les chiffres produits ne sont pas
   vérifiables. C'est le vrai travail, et il ne peut pas être automatisé entièrement.

Pour voir le parcours avant de préparer vos fichiers, suivez la
[section 4](#4-la-marche-à-suivre-de-bout-en-bout) avec l'exemple livré :
12 fiches et 60 questions fictives, en français.

---

## 1. Charger vos documents et vos questions

```text
data/mes-donnees/
├── documents/        fichiers .md ou .txt, sous-dossiers acceptés
└── questions.csv     une ligne par question
```

Les PDF et les fichiers Word sont à convertir en texte avant. `questions.csv` s'écrit dans un
tableur ; le séparateur `;` ou `,` est reconnu, comme l'encodage d'Excel. Exemple :
[exemples/mes-donnees/questions.csv](../exemples/mes-donnees/questions.csv).

| Colonne | Contenu | Si vous l'omettez |
|---|---|---|
| `question` | Obligatoire | |
| `reponse` | La bonne réponse, **courte** | Il ne reste que des juges LLM, non calibrables |
| `document` | Le fichier qui contient la réponse. Plusieurs : `a.md \| b.md` | On ne sait pas si l'échec vient de la recherche ou de la rédaction |
| `fait` | La phrase du document qui donne la réponse. Plusieurs : même ordre que `document` | Pas de mesure « la bonne phrase a-t-elle été retrouvée ? » |
| `type` | Une famille de questions | Tout est mis dans un même sac |
| `id` | Un identifiant stable | Le numéro de ligne sert d'identifiant |

**Une case `document` vide a un sens fort** : le corpus ne contient pas la réponse. Ces
questions mesurent la capacité à dire « je ne sais pas ». Une ligne avec une réponse mais
sans document est donc refusée, sauf si aucune ligne n'a de document.

```bash
uv run ragbench dataset load mes-donnees --raw-dir data/mes-donnees
```

Le chargement s'arrête en disant quoi corriger : colonne inconnue, document mal orthographié,
question en double.

### Et si mes données sont ailleurs, dans une base ou un wiki ?

Écrire un chargeur : une fonction Python qui renvoie un `LoadedDataset`
([base.py](../src/ragbench/datasets/base.py)). Partir de
[dossier.py](../src/ragbench/datasets/dossier.py), changer le nom dans `@register(…)`, puis
importer le fichier dans [\_\_init\_\_.py](../src/ragbench/datasets/__init__.py).

---

## 2. Construire la vérité terrain — l'étape qu'on ne peut pas sauter

**C'est ici que tout se joue.** MultiHop-RAG fournit les réponses gold ; vos documents
techniques, non. Sans elles, la référence déterministe disparaît et il ne reste que des
juges LLM — dont ce banc a mesuré qu'aucun modèle local de 3–4 milliards de paramètres
n'est fiable (voir [JUGES.md](JUGES.md#2-un-modèle-plus-récent-ne-fait-pas-un-meilleur-juge)).

Brancher ses données sans vérité terrain produit des chiffres, pas des mesures.

### Combien de questions annoter ?

Cela dépend du plus petit écart à voir : environ **50 questions pour 20 points, 230 pour
10 points, 930 pour 5 points** ([le calcul](EVALUER-SANS-SE-TROMPER.md#3-compter-les-questions-nécessaires)).
Commencer à 50 permet de repérer les gros défauts, pas de départager deux bons réglages.

Prévoir deux paquets : un pour régler, un pour conclure (`--sample` et `--test`).

### Trois façons de s'y prendre, par ordre de qualité

**a. Les vraies questions de vos utilisateurs, avec la réponse attendue.**
De loin la meilleure. Même 30 questions issues d'un support réel valent mieux que 300
questions inventées.

**b. Un expert métier rédige les questions à partir des documents.**
Correct, mais attention au biais : des questions écrites *depuis* les documents sont
mécaniquement des questions auxquelles le corpus répond. Vos scores seront meilleurs que
la réalité. Corrigez en ajoutant délibérément **20 à 30 % de questions sans réponse dans
le corpus** — sinon vous ne mesurerez jamais l'abstention.

**c. Un LLM génère les questions, un humain valide.**
Le plus rapide, le moins fiable. Acceptable pour amorcer, à condition qu'un humain relise
tout. Le biais du (b) s'applique en pire.

### Le raccourci qui marche : annoter par échantillon

Faire relire 300 questions à un expert est irréaliste. Le protocole efficace :

1. Un modèle (ou un prestataire) annote **tout**.
2. Votre expert relit **30 items tirés au hasard**.
3. On calcule le κ de Cohen entre les deux avec le code du banc.

**κ > 0.8** : bon signe, à confirmer. Sur 30 items l'intervalle reste large ; en relire une
centaine avant de se fier à l'annotation automatique. **κ < 0.6** : on ne garde rien, et les points de désaccord montrent
exactement où votre domaine est ambigu — c'est souvent l'information la plus utile de
l'exercice.

Repères : < 0,4 faible · 0,4–0,6 moyen · 0,6–0,8 substantiel · > 0,8 excellent.

Les deux scripts de [scripts/](../scripts/) donnent le patron exact :
[calibration_juge_externe.py](../scripts/calibration_juge_externe.py) pour la justesse,
[annotation_fidelite.py](../scripts/annotation_fidelite.py) pour la fidélité.

---

## 3. Les réglages à revoir

Tout est dans [configs/mes-essais.yml](../configs/mes-essais.yml), prévu pour être modifié.

| Réglage | Valeur livrée | Quand la changer |
|---|---|---|
| `language` | `french` | Documents dans une autre langue. Sert à la recherche par mots : « sauvegarde » retrouve « sauvegardés ». Les autres configurations du dépôt sont en `english` |
| `chunk_size` | `1000` caractères | À essayer plus petit pour des fiches courtes et structurées |
| `header_fields` | `[title]` | Ajouter `source` si le nom du fichier est parlant. Ce rappel en tête de passage pèse sur la justesse |
| `judge` | `gemma-4-e4b` | Choisir un modèle affiché par `ragbench doctor`, différent du générateur |

Le modèle d'embedding `embed` (bge-m3) est multilingue : rien à changer pour du français.

---

## 4. La marche à suivre, de bout en bout

Les commandes utilisent l'exemple livré. Pour vos données, remplacer
`exemples/mes-donnees` par votre dossier.

```bash
# 1. Le service LLM et la base répondent
uv run ragbench doctor

# 2. Charger les documents et les questions
uv run ragbench dataset load mes-donnees --raw-dir exemples/mes-donnees

# 3. Lancer les trois réglages de mes-essais.yml, puis lire leurs numéros
uv run ragbench run configs/mes-essais.yml --matrix --dataset mes-donnees
uv run ragbench runs

# 4. Noter chaque run (ici 1, 2 et 3)
uv run ragbench eval run 1
uv run ragbench eval run 2
uv run ragbench eval run 3

# 5. Comparer : le réglage de départ contre un seul passage, puis contre sa copie
uv run ragbench compare 1 2
uv run ragbench compare 1 3

# 6. Le tableau de bord : lire les réponses, question par question
uv run streamlit run src/ragbench/ui/app.py
```

**Ce qu'on doit lire à l'étape 5.** Un seul passage ne suffit pas aux questions qui portent sur
deux sites : `native.nuggets/nugget_recall` baisse, conclusion attendue « B moins bon ». La
copie ne doit avoir aucun gagnant : « indecis » est normal, 60 questions ne suffisent pas à
prouver une égalité. Chaque conclusion et la décision à prendre :
[EVALUER-SANS-SE-TROMPER.md](EVALUER-SANS-SE-TROMPER.md#7-lire-la-conclusion).

**Ensuite, sur vos données :**

1. À chaque changement des documents, reconstruire l'index avant de relancer une campagne :
   `uv run ragbench index configs/mes-essais.yml:depart --dataset mes-donnees --force`.
2. Remplacer les variantes de `mes-essais.yml` par votre question, un seul changement par
   variante.
3. Garder des questions pour conclure : `--sample 200 --test 200` au chargement. Régler sur les
   premières, puis relancer les deux finalistes :
   `uv run ragbench run configs/mes-essais.yml:depart --dataset mes-donnees --split test`.
4. Un juge n'est utile que pour ce que `contains` ne voit pas. Le vérifier d'abord :

```bash
uv run ragbench eval run 1 -e native.claims -o judge=gemma-4-e4b -o max_samples=100
uv run ragbench calibrate 1
```

---

## 5. Et si mes données sont confidentielles ?

Le banc est **100 % on-premise** : Postgres en local, inférence via le service LLM
central, aucun appel sortant. Vos documents ne quittent pas votre machine.

Une seule exception, et elle est signalée comme telle dans
[JUGES.md](JUGES.md#3-le-plafond--ce-que-donnerait-un-très-grand-modèle-étalon-externe-optionnel) : la
mesure d'étalonnage par un très grand modèle externe. Elle a été faite **une fois, sur un
corpus public**, pour chiffrer le plafond atteignable. Ne la rejouez pas sur des données
sensibles.
