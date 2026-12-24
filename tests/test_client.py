"""Client LLM : ce qui sort de la machine, ce qui est reessaye, ce qui s'affiche."""

import asyncio
import os

import pytest
from faux_llm import FauxLLM

import ragbench.evaluators  # noqa: F401
from ragbench.llm import LLMClient
from ragbench.settings import Settings


def test_statistiques_d_usage_coupees():
    """La documentation promet « aucun appel sortant » ; Ragas et DeepEval en
    faisaient un a chaque evaluation."""
    assert os.environ["RAGAS_DO_NOT_TRACK"] == "true"
    assert os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] == "1"


def test_le_mot_de_passe_n_est_pas_affiche():
    cfg = Settings(db_password="s3cret-de-test")
    assert "s3cret-de-test" in cfg.dsn
    assert "s3cret-de-test" not in cfg.safe_dsn


@pytest.mark.parametrize("code,appels", [(401, 1), (404, 1), (503, 2)])
def test_seules_les_pannes_passageres_sont_reessayees(code, appels):
    serveur = FauxLLM().demarrer()
    serveur.en_panne = code
    cfg = Settings(llm_base_url=serveur.url, llm_api_key="x", llm_max_retries=2)

    async def appeler():
        async with LLMClient(cfg) as llm:
            await llm.complete("?", model="chat")

    with pytest.raises(Exception, match="service arrete"):
        asyncio.run(appeler())
    assert serveur.appels == appels
    serveur.shutdown()


def test_doctor_sans_cle_ni_services_explique_au_lieu_de_planter(monkeypatch):
    """Le cas du premier lancement."""
    monkeypatch.setenv("LLM_API_KEY", "")
    cfg = Settings(db_port=1, llm_base_url="http://127.0.0.1:1/v1")
    for module in ("db", "llm", "cli"):
        cible = __import__(f"ragbench.{module}", fromlist=["x"])
        nom = "default_settings" if hasattr(cible, "default_settings") else "settings"
        monkeypatch.setattr(cible, nom, cfg)
    from typer.testing import CliRunner

    from ragbench.cli import app

    resultat = CliRunner().invoke(app, ["doctor"])
    assert resultat.exit_code == 1
    assert "postgres" in resultat.output and "inference" in resultat.output


def test_erreur_prevue_en_une_ligne(monkeypatch, capsys):
    from ragbench import cli

    def introuvable():
        raise ValueError("run 99 introuvable")

    monkeypatch.setattr(cli, "app", introuvable)
    with pytest.raises(SystemExit) as arret:
        cli.main()
    assert arret.value.code == 1
    assert capsys.readouterr().out.strip() == "Erreur : run 99 introuvable"
