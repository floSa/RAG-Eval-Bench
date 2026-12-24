"""Ces fonctions decident si un ecart entre deux configs est reel. Une
erreur ici ne produit pas un plantage : elle produit une conclusion fausse
qui a l'air raisonnable. D'ou des tests sur les cas ou la reponse est
connue d'avance."""

import pytest

from ragbench.stats import (
    bootstrap_ci,
    cohen_kappa,
    paired_bootstrap,
    required_n,
)


class TestBootstrapCI:
    def test_encadre_la_moyenne(self):
        ci = bootstrap_ci([0.0, 1.0] * 50, n_boot=1000)
        assert ci.low < ci.mean < ci.high
        assert ci.mean == pytest.approx(0.5, abs=0.01)

    def test_valeurs_constantes_intervalle_nul(self):
        ci = bootstrap_ci([1.0] * 30, n_boot=500)
        assert ci.low == ci.high == 1.0

    def test_intervalle_retrecit_avec_n(self):
        petit = bootstrap_ci([0.0, 1.0] * 10, n_boot=2000)
        grand = bootstrap_ci([0.0, 1.0] * 200, n_boot=2000)
        assert grand.half_width < petit.half_width

    def test_deterministe(self):
        vals = [0.3, 0.7, 0.1, 0.9, 0.5]
        assert bootstrap_ci(vals, n_boot=500).low == bootstrap_ci(vals, n_boot=500).low

    def test_liste_vide(self):
        assert bootstrap_ci([]).n == 0


class TestPairedBootstrap:
    def test_amelioration_systematique_detectee(self):
        a = [0.0] * 100
        b = [1.0] * 100
        res = paired_bootstrap(a, b, n_boot=1000)
        assert res.significant
        assert res.delta == pytest.approx(1.0)
        assert res.n_better == 100

    def test_aucune_difference_non_significative(self):
        vals = [0.0, 1.0] * 50
        res = paired_bootstrap(vals, vals, n_boot=1000)
        assert not res.significant
        assert res.delta == 0.0
        assert res.n_tied == 100

    def test_appariement_gagne_en_puissance(self):
        """Deux configs dont TOUTES les questions s'ameliorent de 0,05.
        La variance entre questions est enorme, mais l'ecart est constant :
        seul un test apparie peut le voir."""
        a = [i / 100 for i in range(100)]
        b = [x + 0.05 for x in a]
        res = paired_bootstrap(a, b, n_boot=2000)
        assert res.significant
        assert res.delta == pytest.approx(0.05, abs=1e-9)

    def test_p_value_jamais_nulle(self):
        res = paired_bootstrap([0.0] * 50, [1.0] * 50, n_boot=1000)
        assert res.p_value > 0

    def test_tailles_incoherentes(self):
        with pytest.raises(ValueError, match="non apparies"):
            paired_bootstrap([1.0], [1.0, 2.0])


class TestCohenKappa:
    def test_accord_parfait_avec_variete(self):
        assert cohen_kappa([1, 0, 1, 0, 1], [1, 0, 1, 0, 1]) == pytest.approx(1.0)

    def test_desaccord_total(self):
        assert cohen_kappa([1, 1, 0, 0], [0, 0, 1, 1]) < 0

    def test_accord_par_hasard_proche_de_zero(self):
        a = [1, 0] * 50
        b = [1, 1, 0, 0] * 25
        assert abs(cohen_kappa(a, b)) < 0.2

    def test_distribution_degeneree_indefinie(self):
        """Si les deux annotateurs notent tout pareil, kappa n'est pas 1 :
        il est indefini. Renvoyer 1.0 laisserait croire a un juge valide
        alors qu'aucune information n'a ete produite."""
        import math

        assert math.isnan(cohen_kappa([1] * 20, [1] * 20))


class TestRequiredN:
    def test_effet_plus_petit_exige_plus_de_questions(self):
        assert required_n(0.05) > required_n(0.20)

    def test_ordre_de_grandeur_plausible(self):
        """Ecart de 10 points, 25 % de questions en desaccord : 189 questions.
        Verifie par simulation : a n = 200, l'ecart est vu 8 fois sur 10."""
        assert required_n(0.10, discordance=0.25) == 189
        import random

        rng = random.Random(3)
        vus = 0
        for _ in range(150):
            tirages = [rng.random() for _ in range(200)]
            a = [float(0.175 <= u < 0.25) for u in tirages]
            b = [float(u < 0.175) for u in tirages]
            vus += paired_bootstrap(a, b, n_boot=300).outcome() == "B meilleur"
        assert 0.7 < vus / 150 < 0.92


def binaires(n, b_seul=0, a_seul=0):
    """n questions binaires : b_seul reussies par B seulement, a_seul par A."""
    pareilles = n - b_seul - a_seul
    a = [0.0] * b_seul + [1.0] * a_seul + [float(i % 2) for i in range(pareilles)]
    b = [1.0] * b_seul + [0.0] * a_seul + [float(i % 2) for i in range(pareilles)]
    return a, b


class TestConclusion:
    """Le mot que lit l'utilisateur, sur des cas dont on connait la reponse."""

    def conclure(self, *cas, **kw):
        return paired_bootstrap(*binaires(*cas), n_boot=2000).outcome(**kw)

    def test_les_cinq_conclusions(self):
        assert self.conclure(200, 40, 5) == "B meilleur"
        assert self.conclure(200, 5, 40) == "B moins bon"
        assert self.conclure(200, 3, 3) == "equivalents"
        assert self.conclure(40, 5, 3) == "indecis"
        assert self.conclure(2000, 40, 10) == "negligeable"

    def test_peu_de_questions_identiques_ne_prouvent_rien(self):
        """20 questions, 20 egalites : l'intervalle vaut [0, 0], mais une
        difference sur 1 question sur 10 passerait inapercue."""
        assert self.conclure(20) == "indecis"
        assert self.conclure(60) == "equivalents"

    def test_metrique_ou_moins_c_est_mieux(self):
        """L'interface annoncait « meilleur » pour plus de fausses abstentions."""
        assert self.conclure(200, 40, 5, higher_is_better=False) == "B moins bon"

    def test_ecart_qui_ne_survit_pas_a_holm(self):
        assert self.conclure(200, 40, 5, p_adjusted=0.2) == "a la limite"

    def test_faux_gagnants_sous_5_pourcent(self):
        """Deux configurations de meme niveau, 300 comparaisons simulees."""
        import random

        rng = random.Random(7)
        gagnants = 0
        for _ in range(300):
            a = [float(rng.random() < 0.5) for _ in range(60)]
            b = [x if rng.random() < 0.7 else float(rng.random() < 0.5) for x in a]
            res = paired_bootstrap(a, b, n_boot=300)
            gagnants += res.outcome() in ("B meilleur", "B moins bon")
        assert gagnants / 300 < 0.07


def test_egalites_au_dix_septieme_chiffre():
    """Ecarts de +1/3, +1/3, -1/3 : tout tirage de signes est au moins aussi
    extreme, donc p = 1. Les arrondis en faisaient manquer la moitie."""
    res = paired_bootstrap([2 / 3, 1 / 3, 2 / 3], [1.0, 2 / 3, 1 / 3], n_boot=1000)
    assert res.p_value == 1


class TestHolm:
    def test_exemple_de_reference(self):
        """Exemple classique : p tries 0.01, 0.02, 0.03, 0.04 sur 4 tests."""
        from ragbench.stats import holm

        adj = holm([0.04, 0.01, 0.03, 0.02])
        assert [round(x, 4) for x in adj] == [0.06, 0.04, 0.06, 0.06]

    def test_monotone_et_borne(self):
        from ragbench.stats import holm

        adj = holm([0.9, 0.5, 0.001])
        assert max(adj) <= 1.0
        assert adj[2] <= adj[1] <= adj[0]

    def test_un_seul_test_inchange(self):
        from ragbench.stats import holm

        assert holm([0.03]) == [0.03]


class TestIntervalleDuKappa:
    def test_large_sur_un_petit_echantillon(self):
        """Le meilleur juge publie valait 0,458 sur 48 reponses : l'intervalle
        couvre « faible » comme « substantiel »."""
        import math

        from ragbench.stats import cohen_kappa, kappa_interval

        ref = [1] * 16 + [0] * 32
        juge = [1] * 10 + [0] * 6 + [1] * 6 + [0] * 26
        low, high = kappa_interval(ref, juge)
        assert low < cohen_kappa(ref, juge) < high
        assert high - low > 0.4
        assert math.isnan(kappa_interval([1] * 10, [1] * 10)[0])
