"""Ce que le generateur recoit vraiment, et l'identite des prompts."""

import hashlib
import json

from ragbench.config import MAX_CONTEXT_CHARS, PipelineConfig
from ragbench.rag.generate import _ABSTAIN_CLAUSE, PROMPT_VERSION, TEMPLATES, format_context
from ragbench.rag.retrieve import Context


def passage(texte, rang=1):
    return Context(rang, rang, f"d{rang}", texte, 1.0, rang)


def test_premier_passage_trop_long_coupe_et_non_ecarte():
    """Avec strategy=document, un article de plus de 12 000 caracteres donnait
    un contexte vide : le generateur repondait sans rien avoir lu."""
    contexte = format_context([passage("mot " * 5000), passage("suite", 2)])
    assert contexte.startswith("[1] mot")
    assert len(contexte) == MAX_CONTEXT_CHARS


def test_passages_jamais_lus_signales():
    def avertit(**r):
        return any("jamais lus" in w for w in PipelineConfig(name="t", retrieval=r).warnings())

    assert not avertit(top_k=5)
    assert avertit(top_k=20)


def test_modifier_un_prompt_oblige_a_changer_sa_version():
    """Le hash d'une config ne porte que le nom du template. Si ce test echoue :
    incrementer PROMPT_VERSION, puis recopier ici la nouvelle empreinte."""
    empreinte = hashlib.sha256(
        json.dumps([TEMPLATES, _ABSTAIN_CLAUSE], sort_keys=True).encode()
    ).hexdigest()[:12]
    assert (PROMPT_VERSION, empreinte) == (1, "30ef890f0478")


def generer(texte, **completion):
    import asyncio

    from ragbench.llm import Completion
    from ragbench.rag.generate import generate

    class LLM:
        async def complete(self, *_, **__):
            return Completion(texte, "faux", 1, **completion)

    cfg = PipelineConfig(name="t", generation={"prompt_template": "decompose"})
    return asyncio.run(generate(LLM(), cfg, question="?", contexts=[passage("texte")]))


def test_decompose_garde_la_reponse_finale():
    assert generer("Valve did X.\nANSWER: Sony").answer == "Sony"


def test_decompose_coupe_avant_la_reponse():
    """Les faits citent « Valve » : notes tels quels, ils passaient pour une
    bonne reponse alors que le modele n'a jamais conclu."""
    from ragbench.evaluators.base import is_outage

    res = generer("- Valve released a console\n- Sony", truncated=True)
    assert res.answer == ""
    assert not is_outage({"error": res.error})  # la faute du reglage, pas du service
