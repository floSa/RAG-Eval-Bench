"""Fidelite au niveau de la claim, et ATTRIBUTION DE L'ERREUR.

Reprend l'idee centrale de RAGChecker (Amazon, NeurIPS 2024 D&B) —
decomposer en assertions atomiques et verifier chacune — mais implementee
directement contre le service LLM local, sans la chaine de dependances de
RAGChecker (RefChecker, modeles spacy, litellm).

L'apport unique par rapport a Ragas : ce n'est pas un score de fidelite, ce
sont DEUX chiffres qui designent le coupable.

    claim_precision   part des affirmations de la reponse qui sont
                      soutenues par les passages remontes.
                      Basse -> le GENERATEUR invente.

    claim_recall      part des affirmations de la reponse de reference
                      presentes dans la reponse produite.
                      Basse alors que claim_precision est haute
                      -> le RETRIEVAL n'a pas remonte de quoi repondre.

Un score global de fidelite ne permet pas de choisir entre « changer le
prompt » et « changer le retriever ». Ces deux-la, si.

Limite assumee : l'extraction de claims et la verification passent par le
juge, donc heritent de ses biais. La proportion de sorties non parsables
est publiee a cote de chaque metrique — un score calcule sur 40 % des
questions n'est pas un score.
"""

from __future__ import annotations

import re
from typing import Any

from .base import EvalContext, Score, register

# La question est fournie : sans elle, une reponse courte (« Oskarn ») n'affirme
# rien. Mesure du 24/12/2026 : 75 reponses justes sur 80 n'etaient pas notees.
_EXTRACT_PROMPT = """Break the answer below into atomic factual claims.
Each claim must be a single standalone statement, understandable without the question.
Resolve pronouns to the entities they refer to.
If the answer is only a name, a number, yes or no, use the question to write the full
statement it makes. Do not judge the answer and do not add facts.
Output one claim per line, prefixed by "- ". No preamble, no numbering.
If the answer states no factual claim, output exactly: NONE

Question:
{question}

Answer:
{text}

Claims:"""

_VERIFY_PROMPT = """You check whether a claim is supported by reference passages.

Claim:
{claim}

Passages:
{passages}

Reply with exactly one word:
SUPPORTED   - the passages state or directly entail the claim
CONTRADICTED - the passages state the opposite
NEUTRAL     - the passages neither support nor contradict the claim

Answer:"""

MIN_FOR_VERDICT = 10

_NEGATED = re.compile(r"\bNOT\s+SUPPORTED\b|\bUNSUPPORTED\b")
_LABEL = re.compile(r"\b(SUPPORTED|CONTRADICTED|NEUTRAL)\b")


def parse_label(completion: Any) -> str:
    """Verdict du juge, ou UNPARSED (appel en echec, texte sans verdict).

    « **SUPPORTED** » est un verdict : le compter faux parce qu'il est en gras
    noterait la mise en forme du juge.
    """
    text = completion.text.upper() if completion else ""
    if _NEGATED.search(text):
        return "NEUTRAL"
    match = _LABEL.search(text)
    return match.group(1) if match else "UNPARSED"


_LINE = re.compile(r"^\s*[-*•]\s*(.+?)\s*$", re.MULTILINE)


def parse_claims(text: str, *, max_claims: int = 12) -> list[str]:
    """Extrait les claims d'une sortie de LLM.

    Tolerant par construction : un petit modele repond tantot en tirets,
    tantot en lignes nues, parfois avec un preambule. Exiger un format
    strict transformerait une variation de style en score de zero.
    """
    if not text or text.strip().strip("-*. ").upper() == "NONE":
        return []

    claims = [m.group(1).strip() for m in _LINE.finditer(text)]
    if not claims:
        claims = [
            line.strip()
            for line in text.splitlines()
            if len(line.strip()) > 15 and not line.strip().endswith(":")
        ]
    # Borne dure : une reponse verbeuse produirait des dizaines de claims et
    # ferait exploser le cout de verification sans rien apporter.
    return [c for c in claims if len(c) > 10][:max_claims]


@register
class NativeClaims:
    name = "native.claims"
    requires = ("judge",)

    async def evaluate(self, ctx: EvalContext) -> list[Score]:
        limit = int(ctx.options.get("max_samples", 50))
        model = ctx.config.models.judge

        usable = [
            p for p in ctx.predictions
            if (p.get("answer") or "").strip()
            and not p.get("error")
            and not p.get("abstained")
        ][:limit]

        if not usable:
            return [
                Score(
                    "coverage", 0.0, None,
                    {"note": "aucune reponse exploitable (toutes vides, en erreur ou abstenues)"},
                )
            ]

        # --- 1. extraction des claims, en un seul lot ---------------------
        answer_extractions = await ctx.llm.complete_many(
            [
                _EXTRACT_PROMPT.format(question=p["question"], text=(p["answer"] or "")[:3000])
                for p in usable
            ],
            model=model, role="judge", temperature=0.0, max_tokens=512, thinking=False,
        )
        gold_extractions = await ctx.llm.complete_many(
            [
                _EXTRACT_PROMPT.format(
                    question=p["question"], text=(p.get("gold_answer") or "")[:3000]
                )
                for p in usable
            ],
            model=model, role="judge", temperature=0.0, max_tokens=512, thinking=False,
        )

        out: list[Score] = []
        precisions: list[float] = []
        recalls: list[float] = []
        n_unparsed = 0

        for prediction, answer_raw, gold_raw in zip(usable, answer_extractions, gold_extractions, strict=True):
            qid = prediction["question_id"]
            if answer_raw is None:
                n_unparsed += 1
                out.append(Score("claim_precision", None, qid, {"unparsed": True}))
                continue

            answer_claims = parse_claims(answer_raw.text)
            gold_claims = parse_claims(gold_raw.text) if gold_raw else []
            passages = "\n\n".join(
                c["text"][:1200] for c in (prediction.get("contexts") or [])
            )

            if not answer_claims:
                out.append(
                    Score("claim_precision", None, qid, {"note": "aucune claim extraite"})
                )
                continue

            # --- 2. chaque claim de la reponse contre le contexte ---------
            verdicts = await ctx.llm.complete_many(
                [
                    _VERIFY_PROMPT.format(claim=c[:500], passages=passages or "(aucun passage)")
                    for c in answer_claims
                ],
                model=model, role="judge", temperature=0.0, max_tokens=6, thinking=False,
            )
            labels = [parse_label(v) for v in verdicts]
            supported = labels.count("SUPPORTED")
            contradicted = labels.count("CONTRADICTED")
            judged = len(labels) - labels.count("UNPARSED")

            precision = supported / judged if judged else None
            if precision is not None:
                precisions.append(precision)
            out.append(
                Score(
                    "claim_precision", precision, qid,
                    {
                        "n_claims": len(answer_claims),
                        "supported": supported,
                        "contradicted": contradicted,
                        "unparsed": len(labels) - judged,
                        # Les claims contredites sont le signal le plus fort
                        # d'hallucination : le contexte dit l'inverse.
                        "contradicted_claims": [
                            c[:200] for c, label in zip(answer_claims, labels, strict=True)
                            if label == "CONTRADICTED"
                        ][:3],
                    },
                )
            )

            # --- 3. les claims de reference sont-elles dans la reponse ? ---
            if gold_claims:
                gold_verdicts = await ctx.llm.complete_many(
                    [
                        _VERIFY_PROMPT.format(
                            # Avec la question : « Oskarn » seul ne soutient rien.
                            claim=c[:500],
                            passages=f"Question: {prediction['question']}\n"
                                     f"Answer: {(prediction['answer'] or '')[:3000]}",
                        )
                        for c in gold_claims
                    ],
                    model=model, role="judge", temperature=0.0, max_tokens=6, thinking=False,
                )
                gold_labels = [parse_label(v) for v in gold_verdicts]
                if "UNPARSED" in gold_labels:
                    out.append(Score("claim_recall", None, qid, {"unparsed": True}))
                    continue
                covered = gold_labels.count("SUPPORTED")
                recall = covered / len(gold_claims)
                recalls.append(recall)
                out.append(
                    Score(
                        "claim_recall", recall, qid,
                        {"n_gold_claims": len(gold_claims), "covered": covered},
                    )
                )

        # --- agregats et attribution --------------------------------------
        def _mean(values: list[float]) -> float | None:
            return sum(values) / len(values) if values else None

        mean_precision = _mean(precisions)
        mean_recall = _mean(recalls)

        for name, values in [
            ("claim_precision", precisions),
            ("claim_recall", recalls),
        ]:
            out.append(
                Score(
                    f"mean_{name}", _mean(values), None,
                    {
                        "n_scored": len(values),
                        "n_submitted": len(usable),
                        "coverage": round(len(values) / len(usable), 4) if usable else 0.0,
                        "judge": model,
                    },
                )
            )

        # Le verdict d'attribution, formule en clair : c'est la sortie que le
        # lecteur doit retenir, pas les trois chiffres separes.
        # Pas de verdict sur une poignee de notes : une seule reponse notee sur
        # 80 suffisait a accuser une recherche parfaite.
        if min(len(precisions), len(recalls)) >= max(MIN_FOR_VERDICT, len(usable) / 2):
            if mean_precision >= 0.7 and mean_recall < 0.5:
                verdict = (
                    "le generateur est fidele mais incomplet : les passages remontes "
                    "ne contiennent pas de quoi repondre -> agir sur le RETRIEVAL"
                )
            elif mean_precision < 0.5:
                verdict = (
                    "une part importante des affirmations n'est pas soutenue par le "
                    "contexte -> agir sur le GENERATEUR (prompt, modele, abstention)"
                )
            else:
                verdict = "pas de defaut dominant : precision et rappel sont du meme ordre"
            out.append(
                Score(
                    "attribution", None, None,
                    {
                        "verdict": verdict,
                        "claim_precision": round(mean_precision, 4),
                        "claim_recall": round(mean_recall, 4),
                    },
                )
            )

        out.append(
            Score(
                "coverage", len(precisions) / len(usable), None,
                {
                    "n_scored": len(precisions),
                    "n_usable": len(usable),
                    "n_total": len(ctx.predictions),
                    "n_unparsed": n_unparsed,
                    "note": "part des reponses soumises au juge qui ont recu une note",
                },
            )
        )
        return out


__all__: list[Any] = ["NativeClaims", "parse_claims"]
