"""Decoupage des questions et controle d'un jeu avant chargement."""

from corpus_fictif import corpus

from ragbench.datasets import split_questions, stratified_sample
from ragbench.datasets.base import LoadedDataset


def questions(n=300):
    return [{"external_id": f"q{i:03d}", "question": f"q {i} ?",
             "question_type": "abc"[i % 7 % 3], "gold_evidence": []} for i in range(n)]


def test_reglage_et_verdict_ne_partagent_aucune_question():
    qs = questions()
    split_questions(qs, sample=100, test=80)
    paquets = {s: {q["external_id"] for q in qs if q["split"] == s}
               for s in ("eval", "test", "pool")}
    assert [len(paquets[s]) for s in ("eval", "test", "pool")] == [100, 80, 120]
    assert not paquets["eval"] & paquets["test"]


def test_ajouter_un_jeu_de_test_ne_change_pas_l_echantillon_de_reglage():
    """Sinon les runs deja faits ne se compareraient plus aux nouveaux."""
    sans, avec = questions(), questions()
    split_questions(sans, sample=100)
    split_questions(avec, sample=100, test=50)
    eval_de = [{q["external_id"] for q in qs if q["split"] == "eval"} for qs in (sans, avec)]
    assert eval_de[0] == eval_de[1] == {
        q["external_id"] for q in stratified_sample(questions(), 100)
    }


def test_echantillon_a_la_taille_demandee():
    """Trois types de 1/3 chacun, 100 demandees : l'arrondi en donnait 99."""
    qs = [{"external_id": f"{i:03d}", "question_type": "abc"[i % 3]} for i in range(300)]
    assert len(stratified_sample(qs, 100)) == 100


def charge(docs, qs):
    return LoadedDataset("t", "t", "t", docs, qs)


def test_document_attendu_introuvable_signale():
    docs = [{"external_id": "DOC-001"}]
    bonne = {"external_id": "q1", "question": "a ?",
             "gold_evidence": [{"document_external_id": "DOC-001"}]}
    faute = {**bonne, "external_id": "q2", "question": "b ?",
             "gold_evidence": [{"document_external_id": "DOC-01"}]}
    assert charge(docs, [bonne]).problems() == []
    assert "q2 -> DOC-01" in charge(docs, [bonne, faute]).problems()[0]


def test_corpus_fictif_sans_defaut():
    docs, qs = corpus()
    assert (len(docs), len(qs)) == (80, 96)
