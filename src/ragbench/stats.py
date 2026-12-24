"""Statistiques de comparaison de runs.

Raison d'etre : sur 200 questions, un ecart de 2 points entre deux configs
n'est pas un resultat, c'est du bruit. Un banc qui affiche des moyennes
nues invite a conclure de travers, et c'est exactement l'erreur que ce
projet doit rendre impossible.

Deux outils, chacun pour une question distincte :

  bootstrap_ci      « quelle est la precision de cette mesure ? »
  paired_bootstrap  « B est-il meilleur que A ? »  <- le plus important

Le caractere APPARIE est le point central. Deux configs sont evaluees sur
les MEMES questions ; comparer leurs intervalles de confiance separes
ignore cette information et perd enormement de puissance — deux
intervalles qui se chevauchent peuvent parfaitement recouvrir une
difference systematique. On compare donc la distribution des ECARTS
question par question.

Aucune dependance : `statistics` et `random` de la bibliotheque standard
suffisent, et le bootstrap evite d'avoir a supposer une loi normale sur des
scores bornes a [0, 1] souvent bimodaux.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import fmean, stdev


@dataclass
class Interval:
    mean: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.4f} [{self.low:.4f}, {self.high:.4f}] (n={self.n})"

    @property
    def half_width(self) -> float:
        return (self.high - self.low) / 2


@dataclass
class Comparison:
    """Resultat d'une comparaison appariee entre deux runs."""

    mean_a: float
    mean_b: float
    delta: float          # b - a
    ci_low: float
    ci_high: float
    p_value: float
    n_pairs: int
    n_better: int         # questions ou b > a
    n_worse: int
    n_tied: int
    # Plus petit ecart que ce nombre de questions laisse voir 8 fois sur 10.
    detectable: float = float("nan")

    @property
    def significant(self) -> bool:
        """Vrai si l'intervalle de confiance de l'ecart exclut zero.

        Critere unique et explicite. Note qu'il ne dit rien de l'ampleur :
        un ecart significatif de 0,01 reste sans interet pratique.
        """
        return (self.ci_low > 0) or (self.ci_high < 0)

    def equivalent(self, margin: float) -> bool:
        """L'ecart est-il prouve PLUS PETIT que la marge ?

        « Pas de difference visible » et « pas de difference » sont deux
        resultats : le premier s'obtient toujours, il suffit de poser peu de
        questions. Ici tout l'intervalle doit tenir dans la marge (test
        d'equivalence, en version prudente : intervalle a 95 % et non 90 %).

        Le minimum de 3 / marge questions vient de la « regle de trois » : sur
        n questions toutes identiques, jusqu'a 3 / n des questions peuvent
        encore differer sans qu'on l'ait vu. L'intervalle, lui, vaudrait [0, 0].
        """
        return (
            self.n_pairs * margin >= 3 and -margin < self.ci_low and self.ci_high < margin
        )

    def outcome(
        self, *, margin: float = 0.05, p_adjusted: float | None = None,
        higher_is_better: bool = True,
    ) -> str:
        """Conclusion, parmi cinq. Le mot « meilleur » suppose que l'intervalle
        ET la p-value (corrigee s'il y a plusieurs metriques) concordent."""
        p = self.p_value if p_adjusted is None else p_adjusted
        if self.significant and p < 0.05:
            if self.equivalent(margin):
                return "negligeable"
            return "B meilleur" if (self.delta > 0) == higher_is_better else "B moins bon"
        if self.significant or self.p_value < 0.05:
            return "a la limite"
        return "equivalents" if self.equivalent(margin) else "indecis"


OUTCOMES = {
    "negligeable": "ecart reel, mais plus petit que la marge",
    "a la limite": "les criteres ne concordent pas : a refaire avec plus de questions",
    "equivalents": "ecart prouve plus petit que la marge",
    "indecis": "pas assez de questions pour trancher, dans un sens comme dans l'autre",
}


def bootstrap_ci(
    values: list[float], *, n_boot: int = 5000, alpha: float = 0.05, seed: int = 42
) -> Interval:
    """Intervalle de confiance par percentiles du bootstrap.

    Bootstrap plutot que t de Student : les scores d'evaluation sont bornes
    a [0, 1] et souvent bimodaux (0 ou 1 sur une metrique binaire). Un
    intervalle normal deborderait alors hors de [0, 1] et serait mal
    calibre.
    """
    if not values:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    if len(values) == 1:
        return Interval(values[0], values[0], values[0], 1)

    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot)
    )
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return Interval(fmean(values), lo, hi, n)


def paired_bootstrap(
    a: list[float], b: list[float], *, n_boot: int = 5000, alpha: float = 0.05, seed: int = 42
) -> Comparison:
    """Compare deux runs sur les memes questions, dans le meme ordre.

    On bootstrappe la moyenne des ECARTS (b_i - a_i), pas les deux
    moyennes separement : la variance entre questions — enorme, certaines
    questions sont dures pour tout le monde — s'annule dans l'ecart. C'est
    ce qui rend detectable une amelioration de quelques points.

    p_value : test de permutation bilateral. Sous l'hypothese nulle, le
    signe de chaque ecart est arbitraire ; on tire des signes au hasard et
    on compte combien de fois on obtient un ecart moyen au moins aussi
    extreme que l'observe.
    """
    if len(a) != len(b):
        raise ValueError(f"echantillons non apparies : {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("aucune paire a comparer")

    deltas = [bi - ai for ai, bi in zip(a, b, strict=True)]
    observed = fmean(deltas)
    rng = random.Random(seed)
    n = len(deltas)

    boot = sorted(
        fmean(deltas[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot)
    )
    lo = boot[int((alpha / 2) * n_boot)]
    hi = boot[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]

    rng_perm = random.Random(seed + 1)
    extreme = sum(
        1
        for _ in range(n_boot)
        # Tolerance : 1 - 2/3 et 2/3 - 1/3 different au 17e chiffre, et une
        # egalite manquee rendrait la p-value trop petite.
        if abs(fmean(d if rng_perm.random() < 0.5 else -d for d in deltas))
        >= abs(observed) - 1e-12
    )
    # +1 au numerateur et au denominateur : evite p=0, qui laisserait croire
    # a une certitude que n observations ne peuvent pas donner.
    p_value = (extreme + 1) / (n_boot + 1)

    return Comparison(
        mean_a=fmean(a),
        mean_b=fmean(b),
        delta=observed,
        ci_low=lo,
        ci_high=hi,
        p_value=p_value,
        n_pairs=n,
        n_better=sum(1 for d in deltas if d > 0),
        n_worse=sum(1 for d in deltas if d < 0),
        n_tied=sum(1 for d in deltas if d == 0),
        detectable=max(2.8 * stdev(deltas) / math.sqrt(n), 3 / n) if n > 1 else float("nan"),
    )


def cohen_kappa(rater_a: list[float], rater_b: list[float]) -> float:
    """Accord entre deux annotateurs, corrige du hasard.

    C'est LA mesure qui valide un juge LLM. Un juge dont le kappa contre
    l'humain est faible ne produit pas une metrique, il produit une
    opinion — et l'ecart entre les deux ne se voit pas dans la moyenne des
    scores, qui peut etre parfaitement plausible.

    Reperes usuels : < 0,4 faible ; 0,4-0,6 moyen ; 0,6-0,8 substantiel ;
    > 0,8 excellent. Les valeurs sont arrondies a l'entier, donc a n'utiliser
    que sur des echelles discretes (binaire ou ordinale courte).
    """
    if len(rater_a) != len(rater_b):
        raise ValueError(f"listes de tailles differentes : {len(rater_a)} vs {len(rater_b)}")
    if not rater_a:
        return float("nan")

    a = [round(x) for x in rater_a]
    b = [round(x) for x in rater_b]
    n = len(a)

    observed = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n

    categories = set(a) | set(b)
    expected = sum(
        (a.count(c) / n) * (b.count(c) / n) for c in categories
    )
    if expected == 1.0:
        # Accord total ET distribution degeneree (tout le monde note pareil) :
        # kappa est indefini. Renvoyer 1.0 masquerait le fait qu'aucune
        # information n'a ete produite.
        return float("nan")
    return (observed - expected) / (1 - expected)


def kappa_interval(
    rater_a: list[float], rater_b: list[float], *, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """Intervalle a 95 % du kappa, par bootstrap sur les questions.

    Avec 20 a 50 reponses jugees, un kappa affiche a 0,45 peut valoir 0,1 comme
    0,7 : sans l'intervalle, on classe des juges sur du bruit.
    """
    n = len(rater_a)
    rng = random.Random(seed)
    values = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([rater_a[i] for i in idx], [rater_b[i] for i in idx])
        if not math.isnan(k):
            values.append(k)
    if not values:
        return float("nan"), float("nan")
    values.sort()
    return values[int(0.025 * len(values))], values[min(len(values) - 1, int(0.975 * len(values)))]


def required_n(effect: float, *, discordance: float = 0.3) -> int:
    """Nombre de questions pour voir un ecart donne 8 fois sur 10 (seuil 5 %).

    `discordance` : part des questions ou les deux configurations n'ont pas le
    meme score. Elle mesure la variance de l'ecart apparie, et non celle de
    chaque configuration : plus elles se ressemblent, moins il faut de
    questions. Approximation normale, pour dimensionner avant de lancer.
    """
    if not 0 < effect <= discordance <= 1:
        raise ValueError("il faut 0 < effet <= discordance <= 1")
    return math.ceil((discordance - effect**2) * ((1.96 + 0.84) / effect) ** 2)


def holm(p_values: list[float]) -> list[float]:
    """p-values ajustees par la procedure de Holm-Bonferroni, dans l'ordre d'entree.

    A appliquer des qu'une meme decision s'appuie sur plusieurs tests : une
    matrice de variantes, plusieurs k, plusieurs metriques. Au seuil de 5 %,
    vingt tests independants sous l'hypothese nulle produisent en moyenne un
    faux positif — la variante « gagnante » serait alors un tirage.

    Holm plutot que Bonferroni : meme garantie sur le risque d'au moins un
    faux positif dans la famille de tests, mais uniformement plus puissant.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        # Le max cumule garde la monotonie : une p-value plus petite ne peut
        # pas recevoir un ajustement plus grand qu'une plus grande.
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted
