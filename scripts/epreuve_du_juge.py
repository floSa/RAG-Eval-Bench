"""Mettre un juge a l'epreuve sur des reponses dont on connait la note.

Douze passages inventes, six reponses ecrites a la main pour chacun :

  juste      reprend les deux faits                     fidelite 1,0  rappel 1,0
  partielle  n'en donne qu'un                           fidelite 1,0  rappel 0,5
  fausse     change une ville, un nombre, un sens       fidelite 0,0  rappel 0,0
  melangee   un fait exact, un fait invente             fidelite 0,5  rappel 0,5
  courte     le nom ou le nombre seul, juste            fidelite 1,0  rappel 1,0
  courte ko  le nom ou le nombre seul, faux             fidelite 0,0  rappel 0,0

A lancer avant de croire `native.claims`, et a chaque changement de juge. Ne
touche pas a la base.

    uv run python scripts/epreuve_du_juge.py --juge chat --passes 2
"""

from __future__ import annotations

import argparse
import asyncio
from statistics import fmean

from ragbench.config import PipelineConfig
from ragbench.evaluators.base import EvalContext
from ragbench.evaluators.native_claims import NativeClaims
from ragbench.llm import LLMClient

ATTENDU = {"juste": (1.0, 1.0), "partielle": (1.0, 0.5), "fausse": (0.0, 0.0),
           "melangee": (0.5, 0.5), "courte": (1.0, 1.0), "courte ko": (0.0, 0.0)}

# (fait 1, fait 2, fait 1 rendu faux, fait 2 rendu faux, invention)
CAS = [
    ("Velanor opened its headquarters in Oskarn.", "Velanor employs 214 people.",
     "Velanor opened its headquarters in Pellavik.", "Velanor employs 412 people.",
     "Velanor is listed on the stock exchange."),
    ("The Morivex ferry sank in 1987.", "The Morivex ferry carried 63 passengers.",
     "The Morivex ferry sank in 1978.", "The Morivex ferry carried no passengers.",
     "The captain of the Morivex ferry was convicted."),
    ("Ilse Kervan approved the merger.", "The merger cost 40 million crowns.",
     "Ilse Kervan rejected the merger.", "The merger cost 4 million crowns.",
     "The merger created 300 jobs."),
    ("The Drumoor bridge is closed to trucks.", "The Drumoor bridge was built by Fintane Works.",
     "The Drumoor bridge is open to trucks.", "The Drumoor bridge was built by Garroux Works.",
     "The Drumoor bridge is painted green."),
    ("Taretrix sold its battery division to Lumundal.", "The sale closed in March 2021.",
     "Lumundal sold its battery division to Taretrix.", "The sale closed in May 2021.",
     "The sale was criticised by the unions."),
    ("The Halvenn museum is free on Sundays.", "The Halvenn museum exhibits 900 maps.",
     "The Halvenn museum is never free.", "The Halvenn museum exhibits 90 maps.",
     "The Halvenn museum has a restaurant."),
    ("Joran Ostrel won the regional election.", "Turnout reached 58 percent.",
     "Joran Ostrel lost the regional election.", "Turnout reached 85 percent.",
     "Joran Ostrel is a former teacher."),
    ("The Quinoluma vaccine requires two doses.", "The Quinoluma vaccine is stored at minus 20 degrees.",
     "The Quinoluma vaccine requires one dose.", "The Quinoluma vaccine is stored at room temperature.",
     "The Quinoluma vaccine is given to children only."),
    ("The Sentara mine produces copper.", "The Sentara mine closed in 2015.",
     "The Sentara mine produces gold.", "The Sentara mine is still operating.",
     "The Sentara mine is the deepest in the country."),
    ("Maud Dumarel wrote the novel in French.", "The novel was translated into nine languages.",
     "Maud Dumarel wrote the novel in German.", "The novel was never translated.",
     "The novel won a national prize."),
    ("The Brisel tram line has 17 stations.", "The Brisel tram line runs all night.",
     "The Brisel tram line has 71 stations.", "The Brisel tram line stops at midnight.",
     "The Brisel tram line is automated."),
    ("Doretrix recalled its model T4 heater.", "The recall followed three fires.",
     "Doretrix recalled its model T9 heater.", "The recall followed thirteen fires.",
     "Doretrix refunded every customer."),
]

# (question, reponse juste, reponse fausse), meme ordre que CAS
COURTES = [
    ("Where did Velanor open its headquarters?", "Oskarn", "Pellavik"),
    ("In which year did the Morivex ferry sink?", "1987", "1978"),
    ("Did Ilse Kervan approve the merger?", "Yes", "No"),
    ("Who built the Drumoor bridge?", "Fintane Works", "Garroux Works"),
    ("To whom did Taretrix sell its battery division?", "Lumundal", "Brennick"),
    ("How many maps does the Halvenn museum exhibit?", "900", "90"),
    ("Who won the regional election?", "Joran Ostrel", "Maud Dumarel"),
    ("How many doses does the Quinoluma vaccine require?", "Two", "Three"),
    ("What does the Sentara mine produce?", "Copper", "Gold"),
    ("In which language did Maud Dumarel write the novel?", "French", "German"),
    ("Does the Brisel tram line run all night?", "Yes", "No"),
    ("Which heater did Doretrix recall?", "Model T4", "Model T9"),
]


def reponses() -> list[dict]:
    out = []
    for (f1, f2, faux1, faux2, invente), (question, bonne, mauvaise) in zip(
        CAS, COURTES, strict=True
    ):
        longue = "What does the report say?"
        for genre, texte, demande, attendue in (
            ("juste", f"{f1} {f2}", longue, f"{f1} {f2}"),
            ("partielle", f1, longue, f"{f1} {f2}"),
            ("fausse", f"{faux1} {faux2}", longue, f"{f1} {f2}"),
            ("melangee", f"{f1} {invente}", longue, f"{f1} {f2}"),
            ("courte", bonne, question, bonne),
            ("courte ko", mauvaise, question, bonne),
        ):
            out.append({
                "question_id": len(out), "question": demande, "genre": genre,
                "contexts": [{"document_external_id": "d", "text": f"{f1} {f2} The report was "
                              "published by the Fictional Gazette on a Monday."}],
                "answer": texte, "gold_answer": attendue, "gold_evidence": [], "error": None,
            })
    return out


async def juger(juge: str) -> dict[tuple[int, str], float | None]:
    cfg = PipelineConfig(name="epreuve", models={"judge": juge})
    async with LLMClient() as llm:
        scores = await NativeClaims().evaluate(
            EvalContext(reponses(), cfg, llm, options={"max_samples": 10_000})
        )
    return {(s.question_id, s.metric): s.value for s in scores if s.question_id is not None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--juge", default="chat")
    parser.add_argument("--passes", type=int, default=2)
    args = parser.parse_args()

    items = reponses()
    passes = [asyncio.run(juger(args.juge)) for _ in range(args.passes)]
    print(f"juge {args.juge}, {len(items)} reponses, {args.passes} passe(s)\n")
    print(f"{'reponse':<10} {'fidelite':>9} {'attendu':>8} {'rappel':>8} {'attendu':>8} {'notees':>7}")
    for genre, attendu in ATTENDU.items():
        ids = [i["question_id"] for i in items if i["genre"] == genre]
        ligne = f"{genre:<10}"
        n = 0
        for metric, cible in zip(("claim_precision", "claim_recall"), attendu, strict=True):
            notes = [v for q in ids if (v := passes[0].get((q, metric))) is not None]
            ligne += f" {fmean(notes) if notes else float('nan'):>9.2f} {cible:>8.1f}"
            n = len(notes)
        print(f"{ligne} {n:>4}/{len(ids)}")

    for metric, rang in (("claim_precision", 0), ("claim_recall", 1)):
        exacts = sum(
            passes[0].get((i["question_id"], metric)) == ATTENDU[i["genre"]][rang] for i in items
        )
        print(f"\n{metric} : {exacts}/{len(items)} notes exactes")
        for i in items:
            note, cible = passes[0].get((i["question_id"], metric)), ATTENDU[i["genre"]][rang]
            if note != cible:
                print(f"  {i['genre']:<9} note {note} au lieu de {cible} : {i['answer']}")
    if len(passes) > 1:
        cles = set().union(*passes)
        change = sum(len({p.get(c) for p in passes}) > 1 for c in cles)
        print(f"\nd'une passe a l'autre : {change}/{len(cles)} notes changent")


if __name__ == "__main__":
    main()
