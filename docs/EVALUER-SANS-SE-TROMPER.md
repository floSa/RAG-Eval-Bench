# Comment évaluer un RAG sans se tromper

Un RAG répond à des questions en cherchant d'abord des passages dans des documents.
L'évaluer sert à prendre une décision : garder un réglage, le changer, ou admettre qu'on
ne sait pas. Cette page donne les décisions à prendre, dans l'ordre, avec la raison de
chacune et la façon dont ce banc s'en charge.

Les mots techniques sont expliqués dans le [glossaire](GLOSSAIRE.md).

## Les huit décisions

| # | Décision | Règle courte |
|---|---|---|
| 1 | Quelle question je pose ? | Une seule métrique, choisie avant de lancer |
| 2 | Sur quelles questions ? | Une part pour régler, une part jamais regardée pour conclure |
| 3 | Combien de questions ? | Le nombre dépend du plus petit écart qui m'intéresse |
| 4 | Qui note ? | Un calcul si possible, un juge éprouvé sinon |
| 5 | Où est la faute ? | Recherche et réponse se mesurent séparément |
| 6 | L'écart est-il réel ? | Test apparié, question par question |
| 7 | Et si je ne vois pas d'écart ? | « Pas vu » et « pas d'écart » sont deux conclusions |
| 8 | Mon banc est-il juste ? | Lui donner deux cas dont je connais la réponse |

## 1. Choisir la question avant de lancer

Une campagne produit une vingtaine de métriques. Avec un seuil de 5 %, vingt métriques
sans aucun effet en font paraître une « significative » en moyenne. Choisir après coup la
métrique qui a bougé revient à choisir le hasard.

- Écrire la question d'abord : « la recherche hybride augmente-t-elle `recall@5` ? »
- Donner cette métrique à la commande : `ragbench compare 1 2 --metric native.ir/recall@5`.
- Sans `--metric`, le banc teste tout et corrige les p par la méthode de Holm [1]. C'est
  utile pour explorer, plus sévère pour conclure.

## 2. Ne pas conclure sur les questions qui ont servi à régler

Essayer dix réglages sur les mêmes 200 questions et garder le meilleur donne un score trop
beau : une partie de son avance vient de ces questions-là, pas du réglage.

- Mettre des questions de côté au chargement : `ragbench dataset load … --sample 200 --test 200`.
- Régler sur les premières (`eval`), autant de fois qu'on veut.
- Comparer **une seule fois** la version de départ et la version retenue sur les secondes :
  `ragbench run … --split test`.
- Si le résultat déçoit et qu'on règle de nouveau, ces questions sont usées : il en faut
  d'autres.

## 3. Compter les questions nécessaires

Le nombre dépend de l'écart cherché et de la part de questions sur lesquelles les deux
réglages donnent un résultat différent. Pour 30 % de désaccord et 8 chances sur 10 de voir
l'écart :

| Écart cherché | Questions |
|---|---|
| 20 points | 51 |
| 15 points | 97 |
| 10 points | 228 |
| 5 points | 933 |

Calcul : `ragbench.stats.required_n`. Seules les questions qui ont une réponse comptent
pour la justesse.

Trop peu de questions fait rater de vrais progrès, et exagère ceux qu'on voit : c'est un
défaut fréquent des publications du domaine [2]. **Décision** : si le budget donne
50 questions, ne chercher que des écarts d'environ 20 points, ou annoter davantage. Ne pas
lancer dix variantes à 3 points d'écart.

## 4. Choisir qui note

| Ce qu'on a | Qui note | À savoir |
|---|---|---|
| Réponse attendue courte | Un calcul (`contains`) | Toujours le même résultat. Compte faux une réponse juste dite autrement |
| Passages attendus | Un calcul (`recall@k`) | Le plus sûr pour régler la recherche |
| Réponses longues, rédigées | Un modèle juge | À éprouver avant usage |
| Rien | Un modèle juge | Une opinion, pas une mesure |

Un juge préfère souvent les réponses longues, la première proposée, ou celles de sa propre
famille de modèles [3]. Avant de lui confier une décision :

1. **L'éprouver sur des réponses écrites exprès** : `scripts/epreuve_du_juge.py` lui donne
   72 réponses justes, partielles, fausses, mélangées ou très courtes, dont la note est
   connue. Un juge qui met la même note à tout se voit immédiatement.
   Regarder aussi **combien** de réponses ont été notées : une moyenne parfaite sur
   5 réponses parmi 80 ne vaut rien.
2. **Le confronter à une personne sur son propre domaine** : noter une centaine de réponses
   dans l'onglet *Annotation*, puis `ragbench calibrate <run> --reference human`.
3. **Lire l'intervalle du κ, pas le κ.** Sur 30 réponses, un κ de 0,6 peut valoir 0,3 ou
   0,9 : il ne départage pas deux juges.
4. **Garder le même juge des deux côtés** d'une comparaison.

## 5. Chercher où est la faute

Une réponse fausse a deux causes possibles, et les remèdes sont différents.

| Recherche | Réponse | Où agir |
|---|---|---|
| Bons passages | Fausse | Prompt, modèle, taille du contexte |
| Mauvais passages | Fausse | Découpage, mode de recherche, nombre de passages |
| Mauvais passages | Juste | Le modèle savait déjà : la question ne teste pas le RAG |
| Rien à trouver | Répond quand même | Consigne d'abstention |

Deux pièges :

- **Fidèle ne veut pas dire juste.** Une réponse peut suivre exactement un mauvais passage.
- **Toujours publier les deux abstentions.** Un RAG qui refuse tout obtient 100 % de rejets
  corrects. Mettre 20 à 30 % de questions sans réponse dans le jeu.

## 6. Tester l'écart, question par question

Les deux réglages répondent aux mêmes questions. On regarde donc l'écart sur chaque
question : la difficulté propre à chacune s'annule. Comparer deux moyennes, ou deux
intervalles séparés, perd cette information. Le choix du test compte aussi [4] ; le banc
prend un rééchantillonnage (bootstrap) pour l'intervalle et une permutation pour le p, qui
ne supposent pas que les scores suivent une courbe en cloche.

Ne changer **qu'une chose à la fois**. Avec deux changements, on sait que l'ensemble agit,
pas lequel.

## 7. Lire la conclusion

`ragbench compare` rend une des conclusions suivantes. La *marge* est l'écart jugé sans
importance pratique (`--marge`, 5 points par défaut). La fixer avant de regarder.

| Conclusion | Ce que ça veut dire | Décision |
|---|---|---|
| B meilleur / B moins bon | Écart établi | Suivre le résultat, si le coût le permet |
| negligeable | Écart réel, mais plus petit que la marge | Garder le plus simple |
| equivalents | L'écart est prouvé plus petit que la marge | Garder le moins cher |
| a la limite | Les critères ne concordent pas | Plus de questions |
| indecis | Pas assez de questions | Ne rien conclure |

La différence entre *equivalents* et *indecis* est la plus utile de la page. Un p élevé ne
prouve pas l'égalité : il faut montrer que l'écart tient dans la marge. Le principe vient
des essais de médicaments génériques [5].

## 8. Vérifier le banc lui-même

Un banc peut afficher des chiffres précis et faux. Avant de le croire, lui poser deux
questions dont on connaît la réponse :

1. **Un réglage saboté** : un seul passage au lieu de cinq. S'il ne ressort pas moins bon,
   le banc ne voit rien.
2. **Deux fois le même réglage.** S'il annonce un gagnant, il voit du bruit.

Et regarder les pannes. Exemple vécu ici : un serveur de modèles arrêté au tiers d'une
campagne laissait un run « terminé » à 100 % de justesse, calculé sur les seules questions
passées avant la panne. Au-delà de 5 % de pannes, le banc marque désormais le run en échec.

## Avant de publier un chiffre

- [ ] La métrique et la marge étaient choisies avant.
- [ ] Les questions de conclusion n'ont pas servi à régler.
- [ ] Un seul changement entre A et B, même corpus, mêmes modèles, même juge.
- [ ] Le nombre de questions et l'intervalle sont écrits à côté du chiffre.
- [ ] Moins de 5 % de pannes de chaque côté.
- [ ] Si un juge a noté : son accord avec une personne est connu.
- [ ] Le corpus est nommé : le résultat ne vaut pas ailleurs sans nouvelle mesure.

## Sources

Consultées le 24/12/2026 : résumé pour [2], [3] et [4], notice pour [1] et [5].

1. S. Holm, *A Simple Sequentially Rejective Multiple Test Procedure*, Scandinavian Journal
   of Statistics 6(2), p. 65-70, 1979.
2. D. Card et al., [*With Little Power Comes Great Responsibility*](https://aclanthology.org/2020.emnlp-main.745/), EMNLP 2020.
3. L. Zheng et al., [*Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*](https://arxiv.org/abs/2306.05685), NeurIPS 2023.
4. R. Dror et al., [*The Hitchhiker's Guide to Testing Statistical Significance in NLP*](https://aclanthology.org/P18-1128/), ACL 2018.
5. D. J. Schuirmann, [*A comparison of the two one-sided tests procedure and the power approach…*](https://doi.org/10.1007/BF01068419), J. Pharmacokinetics and Biopharmaceutics 15(6), 1987.
