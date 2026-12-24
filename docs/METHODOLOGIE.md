# Méthodologie d'évaluation

Ce document décrit **ce que le banc mesure et pourquoi on peut le croire**. Le cadrage
est dans [CADRAGE.md](CADRAGE.md), la mise en œuvre dans [ARCHITECTURE.md](ARCHITECTURE.md),
les juges LLM dans [JUGES.md](JUGES.md).

**Si le vocabulaire ne vous est pas familier, commencez par le
[GLOSSAIRE.md](GLOSSAIRE.md)** — chaque terme y est expliqué en français simple, sans
formule.

Cette branche (`outil`) ne contient **aucun résultat de corpus**. Les mesures réalisées
sur le corpus public MultiHop-RAG sont sur la branche `main`.

---

## Les questions que le banc permet de trancher

Chaque question appelle une comparaison **appariée** entre deux configurations qui ne
diffèrent que sur un point.

| Question | Ce qu'on fait varier | Ce qu'on lit |
|---|---|---|
| Recherche dense, lexicale ou hybride ? | `retrieval.mode` | `recall@k`, `nDCG@k` |
| Le reranking vaut-il son coût ? | `retrieval.rerank` | `recall@k` et la latence |
| Faut-il rappeler la source dans chaque passage ? | `chunking.header_fields` | Justesse |
| Quel prompt ? | `generation.prompt_template` | Justesse et abstention |
| Quel modèle générateur ? | `models.generator` | Justesse, fausses abstentions, coût |
| Quel modèle juge ? | `models.judge` | κ contre la référence |
| Le RAG bat-il le modèle seul ? | `closed_book` | Justesse |
| Qu'est-ce qui limite le système ? | Rien : diagnostic | `nugget_full_coverage` |

---

## 1. Les trois étages

Une note globale ne se corrige pas. Le banc mesure donc les étages séparément, pour
pouvoir désigner le responsable d'un échec.

| Étage | Question posée | Évaluateurs |
|---|---|---|
| Retrieval | A-t-on remonté les bons passages ? | `native.ir`, `native.nuggets`, `native.erag` |
| Génération | La réponse est-elle fidèle aux passages remontés ? | `native.claims`, `ragas`, `deepeval` |
| Bout en bout | La réponse répond-elle à la question ? | `native.answer` |
| Coût | À quel prix ? | Consommation ventilée par rôle de modèle, dans `runs.usage` |

Second axe, orthogonal : **reference-based** (il faut une vérité terrain — coûteux,
fiable) contre **reference-free** (un juge note sans vérité terrain — bon marché,
dérive). Les évaluateurs `native.*` sont reference-based ou déterministes ; `ragas` et
`deepeval` sont majoritairement reference-free.

---

## 2. Le catalogue d'évaluateurs

| Évaluateur | Apport propre | Déterministe | Coût par question |
|---|---|---|---|
| `native.ir` | recall@k, precision@k, hit_rate@k, nDCG@k, MRR au niveau document | ✅ | nul |
| `native.answer` | exact match, containment, F1 par tokens, *negative rejection*, accuracy ventilée par type | ✅ | nul |
| `native.nuggets` | couverture des faits de référence par les passages remontés (mode lexical) | ✅ | nul |
| `native.erag` | utilité réelle de chaque passage pris isolément | ❌ | `top_k` appels |
| `native.claims` | attribution de l'erreur : générateur ou retrieval ? | ❌ | plusieurs appels |
| `ragas` | les quatre métriques canoniques, avec taux de couverture | ❌ | ~32 s par métrique |
| `deepeval` | seuils pass/fail, donc non-régression en intégration continue | ❌ | ~34 s pour 4 métriques |

Trois précautions de calcul valent d'être connues, parce qu'elles changent les chiffres :

- **Les questions sans réponse sont exclues des métriques de retrieval.** Leur recall
  est *indéfini*, pas nul. Les inclure ferait chuter artificiellement toutes les
  moyennes. Elles sont évaluées à part, sur l'abstention.
- **L'IDCG du nDCG est borné par k.** Le classement parfait *réalisable* contient
  `min(|gold|, k)` documents pertinents. Sans cette borne, une configuration à petit
  `top_k` serait pénalisée pour son `top_k` et non pour son classement.
- **La granularité est le document.** Les chunks sont dédupliqués par document avant
  calcul, en conservant le meilleur rang, parce que la vérité terrain est
  document-level.

---

## 3. La discipline statistique

Sur 200 questions, deux points d'écart sont du bruit. Chaque outil répond à une
question distincte, dans [stats.py](../src/ragbench/stats.py) :

| Outil | Question | Méthode |
|---|---|---|
| `bootstrap_ci` | Quelle est la précision de cette mesure ? | Percentiles du bootstrap, 5 000 tirages |
| `paired_bootstrap` | B est-il meilleur que A ? | Bootstrap sur la moyenne des **écarts** + test de permutation |
| `holm` | Que reste-t-il après avoir testé vingt métriques ? | p corrigées par la méthode de Holm |
| `required_n` | Combien de questions pour voir cet écart ? | Calcul de puissance sur données appariées |
| `cohen_kappa` | Le juge dit-il la même chose que la référence ? | Accord corrigé du hasard |

**L'appariement est le point central.** Deux configurations voient les *mêmes* questions.
La variance entre questions — énorme, certaines sont dures pour tout le monde —
s'annule dans l'écart. Comparer deux intervalles de confiance séparés perdrait cette
information : deux intervalles qui se chevauchent peuvent parfaitement recouvrir une
différence systématique.

**Le bootstrap plutôt qu'un test de Student**, parce que les scores d'évaluation sont
bornés à [0, 1] et souvent bimodaux (0 ou 1 sur une métrique binaire) : un intervalle
normal déborderait hors de [0, 1] et serait mal calibré.

Trois garde-fous de `ragbench compare` :

- **Cinq conclusions, pas deux.** Un écart peut être établi, négligeable, à la limite,
  prouvé plus petit que la marge (« equivalents »), ou indécis. Leur sens et la décision à
  prendre : [EVALUER-SANS-SE-TROMPER.md](EVALUER-SANS-SE-TROMPER.md#7-lire-la-conclusion).
- **La correction pour tests multiples.** Quand toutes les métriques sont testées, les p
  sont corrigées par Holm. `--metric` en désigne une seule, à choisir avant de regarder.
- **Les avertissements.** Corpus, prompt, modèle servi ou juge différents entre les deux
  runs, pannes : la commande le dit avant le tableau.

Vérification par simulation (400 tirages, 20 à 200 questions) : deux réglages identiques
sont déclarés différents dans 4,3 % des cas au plus, et l'intervalle à 95 % contient la
vraie valeur dans 94 à 97 % des cas.

---

## 4. Lire ses résultats

Ordre de lecture recommandé pour un run.

1. **Vérifier la précision.** L'onglet *Runs* donne la demi-largeur de l'intervalle de
   confiance. Un écart plus petit n'est pas mesurable avec ce nombre de questions.
2. **Lire le retrieval avant la génération.**
   - `nugget_full_coverage` bas : les passages remontés ne contiennent pas tous les
     faits nécessaires. Le générateur ne peut pas y remédier.
   - Dans ce cas, changer de prompt ou de modèle ne sert à rien. Agir sur la recherche.
3. **Lire la justesse avec l'abstention.**
   - Fausses abstentions élevées : le modèle refuse de répondre à des questions
     répondables. C'est de la prudence, pas de l'ignorance.
   - Rejet correct bas : le modèle invente une réponse quand il n'y en a pas.
4. **Ne jamais lire la fidélité seule.** Une réponse peut être fidèle aux passages et
   fausse, parce que le mauvais passage a été remonté.
5. **Comparer avec `ragbench compare`.** Jamais deux moyennes côte à côte. Les conclusions
   possibles et la décision à prendre pour chacune :
   [EVALUER-SANS-SE-TROMPER.md](EVALUER-SANS-SE-TROMPER.md#7-lire-la-conclusion).

Précautions :

- **`contains` n'est pas la justesse exacte** : il compte faux une réponse juste dite
  autrement. Relire quelques réponses comptées fausses dans l'onglet *Échecs*.
- **Combien de réponses ont été notées ?** Lire la couverture à côté de chaque moyenne.
- **Un juge non calibré** ne tranche rien : voir la section suivante.

---

## 5. La fiabilité des juges

C'est le point le plus important et le moins intuitif de l'évaluation de RAG : **un juge
non calibré transforme une mesure en opinion, sans prévenir.** Le sujet a produit assez de
résultats pour mériter son propre document — **[JUGES.md](JUGES.md)**.

À retenir : un petit juge peut être excellent sur des phrases courtes et se tromper sur vos
textes. Seul le **κ de Cohen contre une référence**, sur vos données, dit s'il est utilisable.

---

## 6. Défauts qu'un banc trouve et qu'une relecture ne voit pas

Des exemples réels sont sur la branche `main`
([METHODOLOGIE, section 6](https://github.com/floSa/RAG-Eval-Bench/blob/main/docs/METHODOLOGIE.md#6-défauts-trouvés-en-exécutant-pas-en-relisant)).

---

## 7. Ce que le banc ne mesure pas

Sections d'honnêteté, à lire avant d'extrapoler.

- **La robustesse.** Aucun jeu avec bruit injecté, contexte contradictoire ou
  information contrefactuelle. Les benchmarks RGB et CRUD-RAG couvrent ce terrain ; ils
  ne sont pas branchés.
- **La fidélité validée automatiquement.** La calibration automatique ne couvre pas la
  fidélité : elle demande une annotation humaine — voir
  [JUGES.md](JUGES.md#5-fidélité-et-justesse).
- **La latence en conditions réelles.** Les temps mesurés le sont pendant
  une campagne, avec plusieurs questions en parallèle. Ils ne préjugent pas d'une
  latence utilisateur en production.
- **La généralisation d'un corpus à l'autre.** Une conclusion vaut pour le corpus sur
  lequel elle a été mesurée. Un résultat obtenu sur un corpus ne se transpose pas : il se
  refait sur le sien.
- **Le multilingue.** Un corpus a une seule langue (`chunking.language`). Des documents en
  plusieurs langues mélangées rendent la recherche par mots moins bonne.
