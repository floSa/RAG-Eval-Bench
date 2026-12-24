"""Petit corpus invente, au format de MultiHop-RAG.

    uv run python tests/corpus_fictif.py <dossier>
    uv run ragbench dataset load multihop-rag --raw-dir <dossier>

40 entreprises fictives, deux articles chacune : l'un donne la ville, l'autre
le dirigeant. 40 questions « deux articles », 40 « un article », 16 sans
reponse. Une recherche a UN passage ne peut donc jamais reunir les deux
articles d'une question double : on sait d'avance qu'elle est moins bonne
qu'une recherche a cinq passages.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DEBUTS = ["Vel", "Mor", "Tar", "Quin", "Bras", "Lum", "Dor", "Fen"]
FINS = ["anor", "ivex", "oluma", "etrix", "undal"]
VILLES = ["Oskarn", "Pellavik", "Drumoor", "Sentara", "Halvenn", "Miredo", "Tolquay", "Brisel"]
PRENOMS = ["Ilse", "Joran", "Maud", "Teo", "Nadia", "Piotr", "Selma", "Aldo"]
NOMS = ["Kervan", "Ostrel", "Dumarel", "Fintane", "Garroux"]


def corpus() -> tuple[list[dict], list[dict]]:
    docs, questions = [], []

    def article(url, titre, corps):
        docs.append({"url": url, "title": titre, "body": corps, "source": "Fictional Gazette",
                     "category": "business", "author": None, "published_at": "2024-01-15"})

    def question(texte, reponse, genre, faits):
        questions.append({"query": texte, "answer": reponse, "question_type": genre,
                          "evidence_list": [{"url": u, "fact": f} for u, f in faits]})

    societes = [d + f for d in DEBUTS for f in FINS]
    for i, nom in enumerate(societes):
        ville = VILLES[i % 8]
        chef = f"{PRENOMS[i % 8]} {NOMS[i % 5]}"
        lieu = f"{nom} opened its headquarters in the city of {ville}."
        direction = f"{nom} appointed {chef} as chief executive."
        u1, u2 = f"https://exemple.test/{nom}/siege", f"https://exemple.test/{nom}/direction"
        article(u1, f"{nom} settles down", f"{lieu} The building hosts two hundred employees.")
        article(u2, f"New leadership at {nom}", f"{direction} The board voted on a Tuesday.")
        question(f"In which city did {nom} open its headquarters?", ville, "simple", [(u1, lieu)])
        question(f"Which city hosts the headquarters of {nom} and who was appointed chief "
                 f"executive of {nom}?", chef, "double", [(u1, lieu), (u2, direction)])
    for i in range(16):
        question(f"What was the quarterly dividend of Zorblat{i} Industries?",
                 "Insufficient information.", "null_query", [])
    return docs, questions


def ecrire(dossier: Path) -> None:
    dossier.mkdir(parents=True, exist_ok=True)
    docs, questions = corpus()
    (dossier / "corpus.json").write_text(json.dumps(docs), encoding="utf-8")
    (dossier / "MultiHopRAG.json").write_text(json.dumps(questions), encoding="utf-8")


if __name__ == "__main__":
    ecrire(Path(sys.argv[1]))
