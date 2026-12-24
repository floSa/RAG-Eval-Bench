"""Les evaluateurs entiers, sur des cas dont le resultat est calcule a la main.

Les fonctions elementaires ont leurs tests ; ici on verifie ce que
l'evaluateur ECRIT en base, donc ce que les comparaisons liront.
"""

import asyncio

import pytest

from ragbench.config import PipelineConfig
from ragbench.evaluators.base import EvalContext
from ragbench.evaluators.native_answer import NativeAnswer
from ragbench.evaluators.native_claims import NativeClaims
from ragbench.evaluators.native_erag import NativeERAG
from ragbench.evaluators.native_ir import NativeIR
from ragbench.evaluators.native_nuggets import NativeNuggets
from ragbench.llm import Completion


def prediction(qid, *, docs=(), gold=(), answer="", gold_answer="", **extra):
    return {
        "question_id": qid,
        "question": f"question {qid}",
        "contexts": [{"document_external_id": d, "text": f"texte de {d}"} for d in docs],
        "gold_evidence": [{"document_external_id": d, "fact": ""} for d in gold],
        "answer": answer,
        "gold_answer": gold_answer,
        "question_type": "t",
        "abstained": False,
        "error": None,
        **extra,
    }


def evaluer(evaluator, predictions, *, llm=None, metadata=None, **options):
    ctx = EvalContext(
        predictions=predictions,
        config=PipelineConfig(name="t"),
        llm=llm,
        dataset_metadata=metadata or {},
        options=options,
    )
    scores = asyncio.run(evaluator().evaluate(ctx))
    return (
        {(s.question_id, s.metric): s.value for s in scores if s.question_id is not None},
        {s.metric: s.value for s in scores if s.question_id is None},
    )


def test_recherche_calculee_a_la_main():
    """Remontes : x, A, A (doublon), y, B. Attendus : A, B, C.

    Dedoublonne par document : x, A, y, B. Donc au rang 3 : un seul attendu
    (A, rang 2) sur trois ; au rang 1 : aucun ; premier bon au rang 2.
    nDCG@3 = (1/log2(3)) / (1 + 1/log2(3) + 1/2) = 0,6309 / 2,1309 = 0,2961.
    """
    par_question, _ = evaluer(
        NativeIR,
        [
            prediction(1, docs=["x", "A", "A", "y", "B"], gold=["A", "B", "C"]),
            # Un seul document remonte : les places vides comptent dans k.
            prediction(2, docs=["A"], gold=["A"]),
        ],
    )
    assert par_question[2, "precision@3"] == pytest.approx(1 / 3)
    assert par_question[1, "recall@1"] == 0
    assert par_question[1, "recall@3"] == pytest.approx(1 / 3)
    assert par_question[1, "precision@3"] == pytest.approx(1 / 3)
    assert par_question[1, "hit_rate@3"] == 1
    assert par_question[1, "mrr"] == pytest.approx(1 / 2)
    assert par_question[1, "ndcg@3"] == pytest.approx(0.2961, abs=1e-4)


def test_justesse_calculee_a_la_main():
    """Quatre questions avec reponse : juste, fausse, abstention a tort, et
    une abstention qui commence par « No » alors que « No » est attendu.
    Une seule est juste : 1/4. Une question sans reponse, bien refusee."""
    par_question, agregats = evaluer(
        NativeAnswer,
        [
            prediction(1, gold=["A"], gold_answer="Valve", answer="It was Valve."),
            prediction(2, gold=["A"], gold_answer="Valve", answer="It was Sony."),
            prediction(3, gold=["A"], gold_answer="Valve", answer="I don't know", abstained=True),
            prediction(4, gold=["A"], gold_answer="No",
                       answer="No information is available", abstained=True),
            prediction(5, answer="INSUFFICIENT_CONTEXT", abstained=True),
        ],
    )
    assert [par_question[q, "contains"] for q in (1, 2, 3, 4)] == [1, 0, 0, 0]
    assert agregats["accuracy"] == pytest.approx(0.25)
    assert agregats["negative_rejection_rate"] == 1


PANNE = "APITimeoutError: Request timed out."


def test_une_panne_n_est_pas_une_mauvaise_reponse():
    """Un service arrete au milieu d'une campagne faisait perdre la
    configuration en cours : chaque question en panne valait 0 partout."""
    predictions = [
        prediction(1, docs=["A"], gold=["A"], gold_answer="Valve", answer="Valve"),
        prediction(2, gold=["A"], gold_answer="Valve", answer=None, error=PANNE),
        # Panne apres la recherche : les passages restent notables.
        prediction(3, docs=["A"], gold=["A"], gold_answer="Valve", answer="", error=PANNE),
        prediction(4, answer=None, error=PANNE),
    ]
    recherche, _ = evaluer(NativeIR, predictions)
    justesse, agregats = evaluer(NativeAnswer, predictions)
    assert {q for q, _ in recherche} == {1, 3}
    assert {q for q, _ in justesse} == {1}
    assert agregats["accuracy"] == 1
    assert "negative_rejection_rate" not in agregats


def test_une_reponse_vide_compte_contre_la_configuration():
    """max_tokens trop petit : c'est un reglage, donc un zero merite."""
    vide = prediction(1, docs=["A"], gold=["A"], gold_answer="Valve", answer="",
                      error="reponse vide : 512 tokens generes pour max_tokens=512")
    justesse, _ = evaluer(NativeAnswer, [vide])
    assert justesse[1, "contains"] == 0


def test_jeu_sans_passages_de_reference():
    """has_gold_evidence=False : les questions ont une reponse attendue, elles
    ne doivent pas etre notees comme « sans reponse »."""
    justesse, agregats = evaluer(
        NativeAnswer,
        [prediction(1, gold_answer="Valve", answer="Valve")],
        metadata={"has_gold_evidence": False},
    )
    assert justesse[1, "contains"] == 1
    assert "negative_rejection_rate" not in agregats


class FauxJuge:
    """Rend les textes donnes, dans l'ordre des appels. None = appel en echec."""

    def __init__(self, *lots):
        self.lots = list(lots)

    async def complete_many(self, prompts, **_):
        lot = self.lots.pop(0)
        assert len(lot) == len(prompts)
        return [None if t is None else Completion(t, "faux", 1) for t in lot]


def test_fidelite_calculee_a_la_main():
    """Quatre affirmations : soutenue, soutenue en gras, non soutenue,
    verdict illisible. Precision = 2 / 3 verdicts lisibles."""
    affirmations = "\n".join(f"- affirmation numero {i} assez longue" for i in range(4))
    juge = FauxJuge(
        [affirmations],
        ["- la reference tient en une phrase"],
        ["SUPPORTED", "**SUPPORTED**", "NOT SUPPORTED", "maybe"],
        ["SUPPORTED"],
    )
    par_question, _ = evaluer(NativeClaims, [prediction(1, docs=["A"], answer="r")], llm=juge)
    assert par_question[1, "claim_precision"] == pytest.approx(2 / 3)
    assert par_question[1, "claim_recall"] == 1


def test_le_juge_recoit_la_question():
    """« Oskarn » seul n'affirme rien : 75 reponses justes sur 80 n'avaient
    pas de note, et la couverture affichait 83 %."""
    demandes = []

    class Juge(FauxJuge):
        async def complete_many(self, prompts, **_):
            demandes.extend(prompts)
            return await super().complete_many(prompts)

    juge = Juge(["- The headquarters are in Oskarn.", "NONE"],
                ["- The headquarters are in Oskarn.", "NONE"], ["SUPPORTED"], ["SUPPORTED"])
    _, agregats = evaluer(
        NativeClaims,
        [prediction(1, docs=["A"], answer="Oskarn"), prediction(2, docs=["A"], answer="Oskarn")],
        llm=juge,
    )
    assert "question 1" in demandes[0], "extraction"
    assert "question 1" in demandes[-1], "rappel : la reponse est relue avec sa question"
    assert agregats["coverage"] == 0.5


@pytest.mark.parametrize("n_notees,verdict", [(1, False), (12, True)])
def test_pas_de_cause_designee_sur_une_poignee_de_notes(n_notees, verdict):
    """Une seule note sur 80 suffisait a conclure « agir sur le RETRIEVAL »."""
    n = 12
    claims = ["- une affirmation assez longue"] * n_notees + ["NONE"] * (n - n_notees)
    lots = [claims, claims]
    for _ in range(n_notees):
        lots += [["SUPPORTED"], ["NEUTRAL"]]
    _, agregats = evaluer(
        NativeClaims, [prediction(i, docs=["A"], answer="r") for i in range(n)],
        llm=FauxJuge(*lots),
    )
    assert ("attribution" in agregats) is verdict


def test_juge_en_panne_donne_une_absence_pas_un_zero():
    fait = [{"document_external_id": "A", "fact": "un fait"}]
    p = prediction(1, docs=["A"], gold=["A"], gold_answer="Valve", answer="Valve")
    p["gold_evidence"] = fait
    pepites, _ = evaluer(NativeNuggets, [p], llm=FauxJuge([None]), nugget_mode="judge")
    utilite, _ = evaluer(NativeERAG, [p], llm=FauxJuge([None]))
    assert pepites[1, "nugget_recall"] is None
    assert utilite == {}
