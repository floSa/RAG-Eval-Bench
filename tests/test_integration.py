"""Campagnes entieres : vraie base PostgreSQL, faux service LLM.

    docker run -d --rm --name ragbench-test -p 127.0.0.1:55432:5432 \\
      -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg17
    RAGBENCH_TEST_DB_PORT=55432 uv run pytest tests/test_integration.py

Ignores sans RAGBENCH_TEST_DB_PORT : la base visee est EFFACEE a chaque
session, elle ne doit jamais etre deduite d'un .env.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import psycopg
import pytest
from corpus_fictif import ecrire
from faux_llm import FauxLLM
from typer.testing import CliRunner

from ragbench import db, runner
from ragbench.config import PipelineConfig
from ragbench.settings import Settings

PORT = os.environ.get("RAGBENCH_TEST_DB_PORT")
pytestmark = pytest.mark.skipif(not PORT, reason="RAGBENCH_TEST_DB_PORT non defini")

JEU = "multihop-rag"
PAGE = Path(runner.__file__).parents[1] / "ui" / "app.py"


@pytest.fixture(scope="module")
def llm():
    serveur = FauxLLM().demarrer()
    yield serveur
    serveur.shutdown()


@pytest.fixture(scope="module")
def cfg(llm):
    return Settings(
        db_host="127.0.0.1", db_port=int(PORT), db_user="postgres",
        db_password=os.environ.get("RAGBENCH_TEST_DB_PASSWORD", "postgres"),
        db_name="ragbench_test", llm_base_url=llm.url, llm_api_key="x",
        llm_max_retries=1, llm_timeout_s=20,
    )


@pytest.fixture(scope="module")
def cli(cfg, tmp_path_factory):
    """Lance la vraie ligne de commande contre la base d'essai."""
    with psycopg.connect(cfg.admin_dsn, autocommit=True) as conn:
        conn.execute("DROP DATABASE IF EXISTS ragbench_test WITH (FORCE)")
    patch = pytest.MonkeyPatch()
    for module in ("db", "llm", "cli", "runner.campaign", "runner.evaluate",
                   "runner.compare", "runner.diagnose"):
        cible = __import__(f"ragbench.{module}", fromlist=["x"])
        nom = "default_settings" if hasattr(cible, "default_settings") else "settings"
        patch.setattr(cible, nom, cfg)
    from ragbench.cli import app

    def lancer(*args, code=0):
        resultat = CliRunner().invoke(app, [str(a) for a in args], env={"COLUMNS": "200"})
        assert resultat.exit_code == code, resultat.output
        return resultat.output

    lancer("db", "init")
    brut = tmp_path_factory.mktemp("brut")
    ecrire(brut)
    lancer("dataset", "load", JEU, "--raw-dir", brut)
    lancer.brut = brut
    yield lancer
    patch.undo()


def config(name, **retrieval):
    return PipelineConfig(name=name, retrieval={"mode": "hybrid", **retrieval})


def campagne(cfg, pipeline, **kw):
    return asyncio.run(runner.run_campaign(pipeline, dataset_name=JEU, settings=cfg, **kw))


def noter(cfg, run_id, *evaluateurs, **options):
    noms = list(evaluateurs) or ["native.ir", "native.answer", "native.nuggets"]
    return asyncio.run(runner.evaluate_run(run_id, noms, settings=cfg, options=options))


@pytest.fixture(scope="module")
def runs(cli, cfg):
    """Cinq passages contre un seul : on sait d'avance qui gagne."""
    out = {}
    for nom, k in (("k5", 5), ("k1", 1)):
        out[nom] = campagne(cfg, config(nom, top_k=k)).run_id
        noter(cfg, out[nom])
    return out


def scores(cfg, run_id, evaluateur):
    with db.connect(cfg) as conn:
        return conn.execute(
            "SELECT metric, question_id, value, detail FROM scores "
            "WHERE run_id = %s AND evaluator = %s", (run_id, evaluateur)
        ).fetchall()


def test_la_meilleure_configuration_gagne(runs, cfg):
    res = runner.compare(runs["k1"], runs["k5"], evaluator="native.nuggets",
                         metric="nugget_recall", settings=cfg)
    assert res.comparison.significant and res.comparison.delta > 0.2


def test_renoter_ne_melange_pas_deux_reglages(runs, cfg):
    """Un second passage sur 10 questions laissait en base les 70 notes du
    reglage precedent, moyennees avec les nouvelles."""
    noter(cfg, runs["k1"], "native.nuggets", nugget_threshold=0.99, max_samples=10)
    lignes = [s for s in scores(cfg, runs["k1"], "native.nuggets")
              if s["metric"] == "nugget_recall"]
    assert len(lignes) == 10
    # Le mode juge a son propre nom : il n'ecrase plus la mesure lexicale.
    noter(cfg, runs["k1"], "native.nuggets", nugget_mode="judge", max_samples=5)
    assert len(scores(cfg, runs["k1"], "native.nuggets@chat")) >= 5
    noter(cfg, runs["k1"], "native.nuggets")


def test_le_tableau_de_bord_ne_prend_pas_la_reference_pour_un_humain(runs, cfg):
    """`calibrate` ecrit ses valeurs dans `annotations`. L'onglet les relisait
    toutes : il annoncait chaque question « annotee » et un kappa humain de 1."""
    from streamlit.testing.v1 import AppTest

    run_id = runs["k5"]
    runner.calibrate(run_id, settings=cfg)
    with db.connect(cfg) as conn:
        assert runner.human_labels(conn, run_id) == {}
        assert conn.execute("SELECT count(*) AS n FROM annotations").fetchone()["n"] > 0

    app = AppTest.from_file(str(PAGE), default_timeout=60).run()
    assert not app.exception
    app.selectbox(key="annot_run").set_value(run_id).run()
    assert not app.exception
    assert any(c.value == "0 question(s) deja annotee(s)" for c in app.caption)

    # Dix verdicts humains, dont trois opposes a `contains` : accord de 7/10.
    justes = [(s["question_id"], s["value"]) for s in scores(cfg, run_id, "native.answer")
              if s["metric"] == "contains"][:10]
    with db.connect(cfg) as conn:
        for i, (q, v) in enumerate(justes):
            conn.execute(
                "INSERT INTO annotations (run_id, question_id, metric, value) "
                "VALUES (%s, %s, 'correct', %s)", (run_id, q, 1 - v if i < 3 else v),
            )
        conn.commit()
    accord = {f"{c.evaluator}/{c.metric}": c
              for c in runner.calibrate(run_id, reference=runner.HUMAN, settings=cfg)}
    assert accord["native.answer/contains"].n == 10
    assert accord["native.answer/contains"].raw_agreement == pytest.approx(0.7)


def test_filtre_du_tableau_de_bord_sur_un_run_a_un_passage(runs, cfg):
    """Il cherchait recall@5, absent ici, et montrait alors tout le jeu."""
    from streamlit.testing.v1 import AppTest

    par_metrique = {
        m: {s["question_id"]: s["value"] for s in scores(cfg, runs["k1"], evaluateur)
            if s["metric"] == m}
        for evaluateur, m in (("native.ir", "recall@1"), ("native.answer", "contains"))
    }
    attendu = sum(v >= 0.99 and par_metrique["contains"][q] < 0.5
                  for q, v in par_metrique["recall@1"].items())

    app = AppTest.from_file(str(PAGE), default_timeout=60).run()
    app.selectbox(key="fail_run").set_value(runs["k1"]).run()
    filtre = next(r for r in app.radio if r.label == "Filtre")
    filtre.set_value(next(o for o in filtre.options if o.startswith("Retrieval OK"))).run()
    assert not app.exception
    assert any(c.value == f"{attendu} question(s) sur 96" for c in app.caption)
    assert not any("Filtre impossible" in w.value for w in app.warning)


def test_calibration_sur_une_reference_constante(runs, cfg):
    """Tout est juste sur k5 : le kappa vaut 0 quoi que fasse le juge, et le
    banc l'appelait « faible »."""
    assert {s["value"] for s in scores(cfg, runs["k5"], "native.answer")
            if s["metric"] == "contains"} == {1.0}
    accord = {c.metric: c for c in runner.calibrate(runs["k5"], settings=cfg)}
    assert accord["em"].verdict().startswith("indefini")


def test_corpus_modifie_index_refuse_puis_reconstruit(cli, cfg, llm, tmp_path):
    """Apres un rechargement, l'index gardait les anciens passages : la
    campagne evaluait un corpus qui n'existait plus."""
    from corpus_fictif import corpus

    pipeline = config("perime", top_k=3)
    campagne(cfg, pipeline, limit=1)
    docs, questions = corpus()
    docs[0]["body"] = "Velanor moved to Nowhere."
    (tmp_path / "corpus.json").write_text(json.dumps(docs[:-1]))
    (tmp_path / "MultiHopRAG.json").write_text(json.dumps(questions[:-1]))
    fichier = tmp_path / "c.yml"
    fichier.write_text("name: perime\nretrieval: {mode: hybrid, top_k: 3}\n")
    try:
        sortie = cli("dataset", "load", JEU, "--raw-dir", tmp_path)
        assert "1 document(s) retire(s)" in sortie and "1 question(s) mise(s) de cote" in sortie
        with pytest.raises(ValueError, match="ont change"):
            campagne(cfg, pipeline, limit=1)

        # Une reconstruction interrompue ne doit pas passer pour un index complet.
        llm.en_panne = True
        cli("index", fichier, "--dataset", JEU, "--force", code=1)
        llm.en_panne = False
        assert campagne(cfg, pipeline, limit=1).n_failed == 0
        with db.connect(cfg) as conn:
            n = conn.execute("SELECT count(DISTINCT document_id) AS n FROM chunks").fetchone()["n"]
            assert n == 79
            assert conn.execute(
                "SELECT count(*) AS n FROM chunks WHERE text LIKE '%%Nowhere%%'"
            ).fetchone()["n"] == 1
    finally:
        llm.en_panne = False
        cli("dataset", "load", JEU, "--raw-dir", cli.brut)
        cli("index", fichier, "--dataset", JEU, "--force")


def test_service_en_panne_run_marque_en_echec(runs, cfg, llm):
    llm.en_panne = True
    try:
        rapport = campagne(cfg, config("panne", mode="lexical"), limit=5)
    finally:
        llm.en_panne = False
    assert rapport.n_failed == 5
    assert runner.summarize(rapport.run_id, settings=cfg).status == "failed"


def test_panne_en_cours_de_route(cli, runs, cfg, llm):
    """Vu en vrai : serveur tue au tiers, run « completed », justesse 100 %."""
    llm.panne_apres = 4
    try:
        rapport = campagne(cfg, config("coupee", mode="lexical"), limit=12)
    finally:
        llm.panne_apres, llm.en_panne = None, False
    assert rapport.n_failed == 8
    sortie = cli("show", rapport.run_id)
    assert "8/12 questions sans reponse" in sortie


def test_reponses_vides_ne_sont_pas_une_panne(cli, runs, cfg, llm):
    """Un reglage qui rend des reponses vides est mauvais, pas en panne : il
    reste classe, avec zero."""
    llm.muet = True
    try:
        rapport = campagne(cfg, config("muette", mode="lexical"), limit=6)
    finally:
        llm.muet = False
    assert rapport.n_failed == 6
    resume = runner.summarize(rapport.run_id, settings=cfg)
    assert resume.status == "completed"


def test_ex_aequo_ranges_toujours_dans_le_meme_ordre(runs, cfg):
    """« headquarters » donne le meme score lexical a 40 passages."""
    from ragbench.rag.retrieve import _lexical

    with db.connect(cfg) as conn:
        index = conn.execute("SELECT min(id) AS i FROM corpus_indexes").fetchone()["i"]
        # Une ligne reecrite change de place sur le disque : sans departage,
        # c'est cet emplacement qui decidait du classement.
        conn.execute("UPDATE chunks SET ordinal = ordinal WHERE id % 3 = 0")
        ids = [c.chunk_id for c in _lexical(conn, index, "headquarters", 10)]
    assert len(ids) == 10 and ids == sorted(ids)


def test_deux_runs_identiques_pas_de_gagnant(runs, cli, cfg):
    jumeau = campagne(cfg, config("k5-bis", top_k=5)).run_id
    noter(cfg, jumeau)
    conclusions = {r.outcome() for r in runner.compare_all(runs["k5"], jumeau, settings=cfg)}
    # « indecis » reste possible la ou il y a peu de questions (16 sans reponse).
    assert conclusions == {"equivalents", "indecis"}
    sortie = cli("compare", runs["k5"], jumeau, "--metric", "native.answer/contains")
    assert "meme configuration des deux cotes" in sortie
    assert "equivalents" in sortie


def test_modele_change_derriere_l_alias(runs, cfg, llm):
    llm.modele_servi = "faux-2"
    try:
        autre = campagne(cfg, config("k5", top_k=5), limit=5).run_id
    finally:
        llm.modele_servi = "faux-1"
    alertes = runner.comparability_warnings(runs["k5"], autre, settings=cfg)
    assert any("faux-1 puis faux-2" in a for a in alertes)


def test_modele_absent_signale_avant_la_campagne(cli, cfg):
    """configs/recommended.yml demandait un juge que le service ne sert pas."""
    absent = PipelineConfig(name="t", models={"generator": "llama3.2:3b"})
    with pytest.raises(ValueError, match="non servi.*llama3.2:3b.*chat, embed"):
        campagne(cfg, absent)


def test_parcours_complet_sur_ses_propres_donnees(cli, cfg):
    """La page BRANCHER-SES-DONNEES, commande par commande, sur l'exemple livre."""
    from ragbench.rag.retrieve import _lexical

    from ragbench.cli import app

    racine = Path(__file__).parents[1]
    jeu = ("--dataset", "mes-donnees")
    charger = ["dataset", "load", "mes-donnees", "--raw-dir", str(racine / "exemples/mes-donnees")]
    trop = CliRunner().invoke(app, [*charger, "--sample", "200", "--test", "200"])
    assert "--sample 30 --test 30" in str(trop.exception)
    cli(*charger)
    cli("run", racine / "configs/mes-essais.yml", "--matrix", *jeu)
    with db.connect(cfg) as conn:
        depart, sabote, jumeau = (r["id"] for r in conn.execute(
            "SELECT r.id FROM runs r JOIN datasets d ON d.id = r.dataset_id "
            "WHERE d.name = 'mes-donnees' ORDER BY r.id").fetchall())
        # Le dictionnaire francais ramene « sauvegarde » a « sauvegardés ».
        index = conn.execute("SELECT index_id FROM runs WHERE id = %s", (depart,)).fetchone()
        assert _lexical(conn, index["index_id"], "sauvegarde", 5, "french")
    for run in (depart, sabote, jumeau):
        cli("eval", "run", run)
    assert "B moins bon" in cli("compare", depart, sabote,
                                "--metric", "native.nuggets/nugget_recall")
    sortie = cli("compare", depart, jumeau)
    assert "meilleur" not in sortie and "moins bon" not in sortie
    # Sans juge, `calibrate` presentait recall@5 ou mrr comme des juges « faibles ».
    assert "aucun juge a calibrer" in cli("calibrate", depart)
    cli("eval", "run", depart, "-e", "native.nuggets", "-o", "nugget_mode=judge",
        "-o", "judge=chat")
    sortie = cli("calibrate", depart)
    assert "native.nuggets@chat" in sortie and "native.ir" not in sortie
