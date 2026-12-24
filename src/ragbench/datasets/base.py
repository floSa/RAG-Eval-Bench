"""Interface commune des jeux de donnees.

Un loader transforme une source quelconque (fichiers HuggingFace, dossier
de documents maison, export d'un wiki) en deux listes normalisees :
documents et questions. C'est le seul endroit qui connait le format
d'origine ; tout le reste du banc travaille sur cette forme.

Brancher un corpus a soi revient donc a ecrire une fonction qui renvoie un
LoadedDataset — rien d'autre dans le projet n'a a changer.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class LoadedDataset:
    name: str
    source: str
    description: str
    # [{external_id, title, body, metadata}]
    documents: list[dict[str, Any]]
    # [{external_id, question, answer, question_type, gold_evidence, metadata}]
    #
    # gold_evidence : [{document_external_id, fact}]. Une liste VIDE a un
    # sens fort — la question est reputee sans reponse dans le corpus, et
    # sert a mesurer l'abstention. Ne pas confondre avec "evidence non
    # annotee" : un dataset sans verite terrain de retrieval doit le
    # declarer via metadata["has_gold_evidence"] = False.
    questions: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        types: dict[str, int] = defaultdict(int)
        for q in self.questions:
            types[q.get("question_type") or "unknown"] += 1
        unanswerable = sum(1 for q in self.questions if not q.get("gold_evidence"))
        return {
            "documents": len(self.documents),
            "questions": len(self.questions),
            "types": dict(types),
            "unanswerable": unanswerable,
        }


    def problems(self) -> list[str]:
        """Defauts qui faussent les mesures sans provoquer d'erreur.

        Le plus traitre : une faute de frappe dans un identifiant de document
        attendu rend le recall de la question impossible a atteindre, pour
        toutes les configurations.
        """
        out: list[str] = []
        known = {d["external_id"] for d in self.documents}
        ids = [q["external_id"] for q in self.questions]
        texts = [q["question"] for q in self.questions]
        if len(known) < len(self.documents):
            out.append(f"{len(self.documents) - len(known)} identifiant(s) de document en double")
        if len(set(ids)) < len(ids):
            out.append(f"{len(ids) - len(set(ids))} identifiant(s) de question en double")
        if len(set(texts)) < len(texts):
            out.append(f"{len(texts) - len(set(texts))} question(s) posee(s) deux fois")
        lost = [
            f"{q['external_id']} -> {ev['document_external_id']}"
            for q in self.questions
            for ev in q.get("gold_evidence") or []
            if ev["document_external_id"] not in known
        ]
        if lost:
            out.append(f"{len(lost)} document(s) attendu(s) absent(s) du corpus : {lost[0]}…")
        return out


class Loader(Protocol):
    def __call__(self, raw_dir: Path, **kwargs: Any) -> LoadedDataset: ...


_REGISTRY: dict[str, Loader] = {}


def register(name: str) -> Callable[[Loader], Loader]:
    def _decorate(fn: Loader) -> Loader:
        _REGISTRY[name] = fn
        return fn

    return _decorate


def get_loader(name: str) -> Loader:
    if name not in _REGISTRY:
        raise KeyError(f"dataset inconnu : {name} (disponibles : {', '.join(sorted(_REGISTRY))})")
    return _REGISTRY[name]


def available() -> list[str]:
    return sorted(_REGISTRY)


def stratified_sample(
    questions: list[dict[str, Any]], n: int, *, seed: int = 42
) -> list[dict[str, Any]]:
    """Sous-echantillon stratifie par question_type, deterministe.

    Pourquoi stratifier : les types de questions n'ont pas la meme
    difficulte (une comparaison oui/non n'a rien a voir avec une inference
    multi-hop). Un tirage uniforme ferait varier la composition entre deux
    campagnes, et une variation de score refleterait le tirage plutot que
    la config.

    Pourquoi deterministe : toutes les configs d'une matrice doivent voir
    exactement les memes questions, sinon elles ne sont pas comparables.
    """
    if n >= len(questions):
        return list(questions)

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in questions:
        by_type[q.get("question_type") or "unknown"].append(q)

    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    total = len(questions)

    for qtype in sorted(by_type):
        bucket = sorted(by_type[qtype], key=lambda q: q["external_id"])
        rng.shuffle(bucket)
        # Repartition proportionnelle, avec au moins 1 question par type
        # present : perdre entierement une categorie rendrait l'analyse par
        # type impossible.
        quota = max(1, round(n * len(bucket) / total))
        out.extend(bucket[:quota])

    # L'arrondi par strate peut deborder ou manquer la cible : on ajuste
    # sur l'ensemble, toujours de facon deterministe.
    out.sort(key=lambda q: q["external_id"])
    if len(out) > n:
        rng.shuffle(out)
        out = out[:n]
        out.sort(key=lambda q: q["external_id"])
    elif len(out) < n:
        kept = {q["external_id"] for q in out}
        rest = sorted(
            (q for q in questions if q["external_id"] not in kept), key=lambda q: q["external_id"]
        )
        out.extend(rng.sample(rest, n - len(out)))
        out.sort(key=lambda q: q["external_id"])
    return out


def split_questions(
    questions: list[dict[str, Any]], *, sample: int, test: int = 0, seed: int = 42
) -> None:
    """Range chaque question : `eval` (reglage), `test` (verdict) ou `pool` (reserve).

    Choisir la meilleure de dix variantes sur les questions `eval`, puis publier
    son score sur ces MEMES questions, le surestime : une partie de son avance
    est de la chance. Le jeu `test`, jamais regarde pendant les reglages, donne
    le chiffre a publier.
    """
    kept = {q["external_id"] for q in stratified_sample(questions, sample, seed=seed)}
    rest = [q for q in questions if q["external_id"] not in kept]
    if test > len(rest):
        raise ValueError(
            f"--sample {sample} et --test {test} demandent {sample + test} questions, le jeu en a "
            f"{len(questions)}. Reduire les deux, par exemple --sample {len(questions) // 2} "
            f"--test {len(questions) - len(questions) // 2}"
        )
    held_out = (
        {q["external_id"] for q in stratified_sample(rest, test, seed=seed)} if test else set()
    )
    for q in questions:
        q["split"] = (
            "eval" if q["external_id"] in kept
            else "test" if q["external_id"] in held_out
            else "pool"
        )


def read_json(path: Path) -> Any:
    import json

    return json.loads(path.read_text(encoding="utf-8"))
