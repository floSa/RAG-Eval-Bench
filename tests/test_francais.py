"""Ses propres donnees, en francais : chargement et mesures."""

from pathlib import Path

import pytest

from ragbench import datasets as ds
from ragbench.config import PipelineConfig
from ragbench.evaluators.native_answer import contains_gold
from ragbench.evaluators.native_nuggets import lexical_support
from ragbench.rag.generate import detect_abstention

EXEMPLE = Path(__file__).parents[1] / "exemples" / "mes-donnees"
ENTETE = "question;reponse;document;fait\n"


def charger(tmp_path, csv, *, encodage="utf-8", documents=("a.md", "b.txt")):
    (tmp_path / "documents").mkdir()
    for nom in documents:
        (tmp_path / "documents" / nom).write_text(f"# Titre de {nom}\nCorps.", encoding="utf-8")
    (tmp_path / "questions.csv").write_bytes(csv.encode(encodage))
    return ds.get_loader("mes-donnees")(tmp_path)


def test_l_exemple_livre_se_charge():
    jeu = ds.get_loader("mes-donnees")(EXEMPLE)
    assert (len(jeu.documents), len(jeu.questions)) == (12, 60)
    assert jeu.problems() == []
    assert jeu.summary()["unanswerable"] == 12
    # Chaque fait annote est mot pour mot dans son document.
    corps = {d["external_id"]: d["body"] for d in jeu.documents}
    assert all(e["fact"] in corps[e["document_external_id"]]
               for q in jeu.questions for e in q["gold_evidence"])


@pytest.mark.parametrize("encodage", ["utf-8", "utf-8-sig", "cp1252"])
def test_export_excel(tmp_path, encodage):
    jeu = charger(tmp_path, ENTETE + "Où ?;À Orléans;a.md | b.txt;x | y\nSans ?;;;\n",
                  encodage=encodage)
    q, sans = jeu.questions
    assert (q["question"], q["answer"]) == ("Où ?", "À Orléans")
    assert [e["document_external_id"] for e in q["gold_evidence"]] == ["a.md", "b.txt"]
    assert sans["gold_evidence"] == []
    assert jeu.documents[0]["title"] == "Titre de a.md"


@pytest.mark.parametrize("csv,message", [
    ("intitule;reponse\nA;B\n", "colonnes lues"),
    (ENTETE + "Q1;R;a.md;\nQ2;R;;\n", r"ligne\(s\) \[3\] : une reponse mais pas de document"),
    (ENTETE + "Q1;R;a.md | b.txt;un seul\n", "ligne 2 : 2 document"),
    ("question,reponse\nQ,un, deux\n", "ligne 2 : trop de colonnes"),
])
def test_erreur_de_saisie_designee(tmp_path, csv, message):
    with pytest.raises(ValueError, match=message):
        charger(tmp_path, csv)


def test_document_attendu_mal_orthographie(tmp_path):
    assert "a.mdd" in charger(tmp_path, ENTETE + "Q;R;a.mdd;\n").problems()[0]


def test_sans_document_annote_la_recherche_n_est_pas_evaluee(tmp_path):
    jeu = charger(tmp_path, "question;reponse\nQ;R\n")
    assert jeu.metadata["has_gold_evidence"] is False


def test_oui_non():
    assert contains_gold("Non, un seul des deux.", "Non")
    assert not contains_gold("Oui, sauf les serveurs non critiques.", "Non")


@pytest.mark.parametrize("texte,attendu", [
    ("Le contexte ne contient pas cette information.", True),
    ("Je ne sais pas.", True),
    ("Les documents fournis ne mentionnent pas le budget.", True),
    ("Aucune information n'est partagée avec des tiers.", False),
    ("Le site de Tarsanne ne ferme pas.", False),
])
def test_abstention_en_francais(texte, attendu):
    assert detect_abstention(texte) is attendu


def test_mots_outils_francais_ne_couvrent_pas_un_fait():
    fait = "les badges sont dans le coffre pour une visite"
    passage = ["les repas sont dans la salle pour une equipe"]
    assert lexical_support(fait, passage)[0], "le defaut : 5 mots sur 8 en commun"
    assert not lexical_support(fait, passage, language="french")[0]
    assert lexical_support("La sécurité est assurée", ["securite assuree"], language="french")[0]


def test_la_langue_change_l_index_mais_pas_les_empreintes_existantes():
    anglais = PipelineConfig(name="a")
    francais = PipelineConfig(name="a", chunking={"language": "french"})
    assert "language" not in anglais.payload()["chunking"]
    assert anglais.index_hash() == PipelineConfig(name="b").index_hash()
    assert francais.index_hash() != anglais.index_hash()
