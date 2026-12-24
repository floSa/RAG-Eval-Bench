"""Ses propres donnees, sans ecrire de Python : un dossier et un tableau.

    mes-donnees/
    ├── documents/        fichiers .md ou .txt (sous-dossiers acceptes)
    └── questions.csv     une ligne par question

Colonnes de questions.csv (separateur « , » ou « ; », donc un export Excel) :

    id         facultatif, sinon le numero de ligne
    question   obligatoire
    reponse    la bonne reponse, courte
    type       facultatif, sert a repartir l'echantillon
    document   le fichier qui contient la reponse ; plusieurs : « a.md | b.md »
    fait       la phrase qui donne la reponse ; plusieurs : meme ordre que document

Une question sans `document` est une question SANS REPONSE dans le corpus. Si
aucune ligne n'a de document, la recherche n'est pas evaluee.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from .base import LoadedDataset, register

COLONNES = {"id", "question", "reponse", "type", "document", "fait"}
EXTENSIONS = {".md", ".txt"}


def _lire(chemin: Path) -> str:
    """UTF-8, sinon l'encodage d'Excel sous Windows."""
    brut = chemin.read_bytes()
    try:
        return brut.decode("utf-8-sig")
    except UnicodeDecodeError:
        return brut.decode("cp1252")


def _liste(cellule: str | None) -> list[str]:
    return [m.strip() for m in (cellule or "").split("|") if m.strip()]


def _questions(chemin: Path) -> list[dict[str, Any]]:
    texte = _lire(chemin)
    entete = texte.partition("\n")[0]
    separateur = ";" if entete.count(";") > entete.count(",") else ","
    lignes = csv.DictReader(io.StringIO(texte, newline=""), delimiter=separateur)
    colonnes = {(c or "").strip().lower() for c in lignes.fieldnames or []}
    if "question" not in colonnes or colonnes - COLONNES:
        raise ValueError(
            f"{chemin} : colonnes lues {sorted(colonnes)}, attendues {sorted(COLONNES)} "
            "(seule `question` est obligatoire)"
        )

    out, oublis = [], []
    for numero, brute in enumerate(lignes, start=2):
        # Une virgule de trop decale toutes les colonnes : mieux vaut s'arreter.
        if None in brute:
            raise ValueError(f"{chemin}, ligne {numero} : trop de colonnes (guillemets oublies ?)")
        ligne = {k.strip().lower(): (v or "").strip() for k, v in brute.items()}
        if not any(ligne.values()):
            continue
        if not ligne["question"]:
            raise ValueError(f"{chemin}, ligne {numero} : question vide")
        documents, faits = _liste(ligne.get("document")), _liste(ligne.get("fait"))
        if ligne.get("reponse") and not documents:
            oublis.append(numero)
        if faits and len(faits) != len(documents):
            raise ValueError(
                f"{chemin}, ligne {numero} : {len(documents)} document(s) pour {len(faits)} fait(s)"
            )
        out.append({
            "external_id": ligne.get("id") or f"ligne-{numero}",
            "question": ligne["question"],
            "answer": ligne.get("reponse") or None,
            "question_type": ligne.get("type") or None,
            "gold_evidence": [
                {"document_external_id": d, "fact": f}
                for d, f in zip(documents, faits or [""] * len(documents), strict=True)
            ],
        })
    # Sans ce controle, une case oubliee transforme une question normale en
    # question « sans reponse », et y repondre juste compte comme une faute.
    if oublis and any(q["gold_evidence"] for q in out):
        raise ValueError(
            f"{chemin}, ligne(s) {oublis[:5]} : une reponse mais pas de document. Remplir "
            "`document`, ou vider `reponse` si le corpus ne contient pas la reponse"
        )
    return out


@register("mes-donnees")
def load(raw_dir: Path, **_: Any) -> LoadedDataset:
    racine, tableau = raw_dir / "documents", raw_dir / "questions.csv"
    if not racine.is_dir() or not tableau.is_file():
        raise ValueError(
            f"attendu : {racine}/ et {tableau} (changer de dossier avec --raw-dir)"
        )

    documents, vides, ignores = [], [], []
    for chemin in sorted(p for p in racine.rglob("*") if p.is_file()):
        nom = chemin.relative_to(racine).as_posix()
        if chemin.suffix.lower() not in EXTENSIONS:
            ignores.append(nom)
            continue
        texte = _lire(chemin).strip()
        if not texte:
            vides.append(nom)
            continue
        premiere = texte.partition("\n")[0]
        documents.append({
            "external_id": nom,
            "title": premiere[2:].strip() if premiere.startswith("# ") else chemin.stem,
            "body": texte,
            "metadata": {"source": nom},
        })
    if vides:
        raise ValueError(f"document(s) vide(s) : {', '.join(vides[:5])}")
    if not documents:
        raise ValueError(f"aucun fichier .md ou .txt dans {racine}")

    questions = _questions(tableau)
    description = f"documents et questions de {raw_dir}"
    if ignores:
        description += (
            f" ({len(ignores)} fichier(s) ignores, a convertir en .md ou .txt : {ignores[0]}…)"
        )
    return LoadedDataset(
        name="mes-donnees",
        source=str(raw_dir),
        description=description,
        documents=documents,
        questions=questions,
        metadata={"has_gold_evidence": any(q["gold_evidence"] for q in questions)},
    )
