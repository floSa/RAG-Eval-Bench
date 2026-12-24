"""Configuration d'un pipeline RAG.

Principe : *tout* ce qui peut changer un resultat est declare ici, et rien
d'autre. Le hash d'une config est son identite ; deux runs qui partagent un
hash sont comparables, deux runs qui n'en partagent pas ne le sont pas. C'est
ce qui rend le suivi longitudinal possible.

Consequence pratique : ne jamais lire un parametre de pipeline depuis
os.environ ailleurs que dans cette classe. Un parametre hors config est un
parametre invisible dans les resultats.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


# Taille maximale des passages transmis au generateur (cf. rag/generate.py).
MAX_CONTEXT_CHARS = 12000


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ChunkingConfig(_Frozen):
    # chunk_size et chunk_overlap sont en CARACTERES (cf. rag/chunking.py) :
    # une unite neutre vis-a-vis du tokenizer, donc comparable entre
    # generateurs. Compter ~4 caracteres par token en anglais.
    strategy: Literal["fixed", "recursive", "sentence", "document"] = "recursive"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    # En-tete contextuel recopie sur CHAQUE chunk (« contextual chunking »).
    #
    # Ce n'est pas un detail de confort. Sur MultiHop-RAG, les questions
    # referencent explicitement l'organe de presse et la date (« as reported
    # by The Verge », « published on November 1, 2023 »). Sans ces champs
    # dans le texte du chunk, le generateur ne peut PAS verifier la
    # contrainte et repond « le contexte ne contient pas d'article de The
    # Verge » — alors meme que le bon article a ete remonte au rang 2.
    # Observe sur le pilote : c'est la cause principale des abstentions, pas
    # la qualite du retrieval.
    #
    # Langue des documents pour la recherche par mots (dictionnaires fournis par
    # PostgreSQL) et le comptage des mots-outils. « simple » : aucune racine.
    language: Literal[
        "english", "french", "german", "spanish", "italian", "portuguese", "dutch", "simple"
    ] = "english"
    # Champs resolus depuis documents.title et documents.metadata. Liste vide
    # = aucun en-tete (temoin utile : il mesure exactement ce que l'en-tete
    # apporte).
    header_fields: tuple[str, ...] = ("title", "source", "published_at")
    # "chunk"    : en-tete sur chaque chunk (defaut, plus couteux en tokens)
    # "document" : en-tete une seule fois avant decoupage — seul le premier
    #              chunk en herite, ce qui etait le comportement initial et
    #              se revele insuffisant.
    header_scope: Literal["chunk", "document"] = "chunk"
    # Prefixe applique aux passages avant embedding. bge-m3 (modele "embed" du
    # service central) n'en demande aucun ; nomic-embed-text attendait
    # "search_document: " cote corpus et "search_query: " cote question.
    document_prefix: str = ""


class RetrievalConfig(_Frozen):
    # "lexical" = recherche plein-texte Postgres (ts_rank_cd), pas BM25 au
    # sens strict — l'appeler bm25 serait un abus de langage. Sert de
    # temoin lexical face au dense, et de composante du mode hybride.
    mode: Literal["dense", "lexical", "hybrid"] = "dense"
    top_k: int = 5
    # Nombre de candidats remontes avant reranking (ignore si rerank is None).
    fetch_k: int = 20
    # Constante du Reciprocal Rank Fusion pour le mode hybride.
    rrf_k: int = 60
    # "llm"           : le juge note chaque candidat (pointwise, fetch_k appels).
    # "cross_encoder" : reranker dedie, modele designe par rerank_model.
    rerank: Literal["none", "llm", "cross_encoder"] = "none"
    # Modele du cross-encoder, sous la forme "<backend>:<modele>" de la
    # bibliotheque rerankers, par exemple "flashrank:ms-marco-MiniLM-L-12-v2".
    # Le backend fait partie de l'identite : le meme poids servi en ONNX ou
    # en PyTorch ne donne pas exactement les memes scores.
    rerank_model: str | None = None
    # Plafond de chunks conserves par document source.
    #
    # Sans plafond, un article tres proche de la question occupe tout le
    # top_k avec ses propres passages. C'est fatal en multi-hop, ou la
    # reponse exige 2 a 4 documents DIFFERENTS : le recall plafonne alors
    # que la precision semble bonne. L'effet s'aggrave avec les en-tetes
    # contextuels, qui rendent les chunks d'un meme document plus
    # semblables entre eux.
    # Necessite fetch_k > top_k pour avoir de quoi remplacer les chunks
    # ecartes.
    max_per_document: int | None = None
    similarity_threshold: float | None = None
    query_prefix: str = ""
    # Reecriture de la question avant recherche (le pipeline d'origine le
    # faisait en dur ; c'est devenu une variable experimentale).
    query_rewrite: bool = False
    # Decomposition de la question en sous-requetes, chacune cherchee
    # separement, les classements fusionnes par RRF avec celui de la question
    # d'origine. Cible le multi-hop : une question qui exige 3 articles
    # ressemble rarement a chacun d'eux pris isolement.
    query_decompose: bool = False
    max_sub_queries: int = 3
    # HyDE : le generateur redige un passage hypothetique qui repondrait a la
    # question, et c'est CE passage qui est vectorise pour la recherche dense
    # (la recherche lexicale garde la question). Aide quand vocabulaire de la
    # question et des documents divergent ; peut nuire quand ils sont alignes.
    hyde: bool = False
    # Clarification : apres une premiere recherche, le generateur peut poser
    # UNE question de precision a l'utilisateur, puis la recherche est refaite
    # avec sa reponse. En evaluation, l'utilisateur est simule
    # (runner/simulated_user.py) : il sait quels articles il a en tete, pas la
    # reponse. Le gain mesure est donc une borne haute.
    clarify: bool = False

    @model_validator(mode="after")
    def _requete_coherente(self) -> RetrievalConfig:
        if self.max_sub_queries != 3 and not self.query_decompose:
            raise ValueError("max_sub_queries n'a d'effet qu'avec query_decompose=true")
        if self.max_sub_queries < 1:
            raise ValueError("max_sub_queries doit etre >= 1")
        if self.hyde and self.mode == "lexical":
            raise ValueError("hyde n'agit que sur la recherche dense : sans effet en mode lexical")
        return self

    @model_validator(mode="after")
    def _rerank_coherent(self) -> RetrievalConfig:
        # Erreur et non avertissement : un rerank_model sans effet changerait
        # le hash sans changer le pipeline, et deux runs identiques
        # paraitraient differents.
        if self.rerank == "cross_encoder" and not self.rerank_model:
            raise ValueError("rerank=cross_encoder exige rerank_model")
        if self.rerank_model and self.rerank != "cross_encoder":
            raise ValueError(
                f"rerank_model n'a d'effet qu'avec rerank=cross_encoder (rerank={self.rerank})"
            )
        if self.rerank_model and ":" not in self.rerank_model:
            raise ValueError(
                f"rerank_model attendu sous la forme <backend>:<modele>, recu {self.rerank_model!r}"
            )
        return self


class GenerationConfig(_Frozen):
    prompt_template: str = "default"
    temperature: float = 0.0
    # 512 suffit sans raisonnement, pas avec. Mesure faite sur gemma4:e4b :
    # une reponse de 20 caracteres consomme ~465 tokens de generation quand
    # le raisonnement est actif — le budget part entierement dans la
    # reflexion et la reponse visible ressort VIDE. C'est un piege
    # silencieux : ni erreur, ni abstention, juste une chaine vide.
    max_tokens: int = 1024
    # Consigne d'abstention. Sans elle, impossible de mesurer le negative
    # rejection (savoir dire "je ne sais pas").
    allow_abstain: bool = True
    # Raisonnement explicite du modele (« thinking »).
    #   None  = coupe (comme False, cf. llm.thinking_body)
    #   False = desactive
    #   True  = force
    # Variable experimentale a part entiere : sur gemma4:e4b, le desactiver
    # divise les tokens generes par ~70 (499 -> 7 sur un prompt RAG type).
    # Reste a savoir ce que ca coute en justesse — c'est precisement ce que
    # le banc doit mesurer, pas ce qu'on doit supposer.
    #
    # Transmis au service central par requete, dans
    # extra_body.chat_template_kwargs.enable_thinking. Cf. llm.thinking_body.
    thinking: bool | None = None


class ModelConfig(_Frozen):
    """Les 4 roles de modeles. Volontairement independants.

    Contrainte methodologique : judge != generator. Un LLM qui juge ses
    propres sorties surnote systematiquement (biais d'auto-preference,
    documente par le framework CALM). Verifie par PipelineConfig.warnings().
    """

    # Alias du service LLM central (LiteLLM) : chat, embed, rerank.
    generator: str = "chat"
    embedder: str = "embed"
    judge: str = "chat"
    verifier: str | None = None


# Champs ajoutes apres les premiers runs, avec leur valeur neutre. Ils
# n'entrent dans le hash que s'ils s'en ecartent. Sans cette regle, ajouter une
# technique au catalogue changerait le hash de TOUTES les configs existantes,
# et plus aucun run historique ne serait comparable a un nouveau. Tout champ
# ajoute desormais doit etre declare ici, avec la valeur qui reproduit le
# comportement d'avant son ajout.
NEUTRAL_ADDITIONS: dict[tuple[str, str], Any] = {
    ("chunking", "language"): "english",
    ("retrieval", "rerank_model"): None,
    ("retrieval", "query_decompose"): False,
    ("retrieval", "max_sub_queries"): 3,
    ("retrieval", "hyde"): False,
    ("retrieval", "clarify"): False,
}


class PipelineConfig(_Frozen):
    name: str
    description: str = ""
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    seed: int = 42

    def payload(self) -> dict[str, Any]:
        """Contenu hashable : tout sauf le nom et la description, qui sont
        des etiquettes humaines et ne doivent pas changer l'identite."""
        d = self.model_dump()
        d.pop("name", None)
        d.pop("description", None)
        for (section, key), neutral in NEUTRAL_ADDITIONS.items():
            if d.get(section, {}).get(key, neutral) == neutral:
                d[section].pop(key, None)
        return d

    def hash(self) -> str:
        canonical = json.dumps(self.payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    def index_hash(self) -> str:
        """Identite de l'index de corpus.

        Seuls le chunking et l'embedder determinent les vecteurs stockes.
        Deux configs qui ne different que par top_k partagent donc le meme
        index : on ne reindexe pas 600 documents pour changer un k.
        """
        payload = {
            "chunking": self.payload()["chunking"],
            "embedder": self.models.embedder,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    def models_needed(self) -> set[str]:
        """Modeles appeles pendant une campagne (la notation a les siens)."""
        needed = {self.models.generator}
        if self.generation.prompt_template != "closed_book" and self.retrieval.mode != "lexical":
            needed.add(self.models.embedder)
        if self.retrieval.rerank == "llm" or self.retrieval.clarify:
            needed.add(self.models.judge)
        return needed

    def warnings(self) -> list[str]:
        """Problemes methodologiques detectables statiquement.

        Renvoyes plutot que leves : on veut pouvoir lancer une baseline
        volontairement biaisee, a condition que le biais soit trace dans les
        resultats.
        """
        out: list[str] = []
        if self.models.judge == self.models.generator:
            out.append(
                f"judge == generator ({self.models.judge}) : biais d'auto-preference, "
                "les scores de qualite seront optimistes"
            )
        if self.generation.temperature != 0:
            out.append(
                f"temperature={self.generation.temperature} : resultats non reproductibles, "
                "les ecarts entre configs seront confondus avec le bruit d'echantillonnage"
            )
        per_passage = self.chunking.chunk_size + self.chunking.chunk_overlap
        if self.chunking.strategy == "document":
            out.append(
                f"strategy=document : au-dela de {MAX_CONTEXT_CHARS} caracteres cumules, les "
                "passages remontes sont coupes et le generateur ne les lit pas"
            )
        elif self.retrieval.top_k * per_passage > MAX_CONTEXT_CHARS:
            out.append(
                f"top_k={self.retrieval.top_k} x {per_passage} caracteres depasse les "
                f"{MAX_CONTEXT_CHARS} transmis au generateur : les derniers passages comptent "
                "dans le recall mais ne sont jamais lus"
            )
        if self.retrieval.rerank != "none" and self.retrieval.fetch_k <= self.retrieval.top_k:
            out.append(
                f"fetch_k={self.retrieval.fetch_k} <= top_k={self.retrieval.top_k} : "
                "le reranker n'a rien a reordonner"
            )
        return out

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "variants" in data:
            names = [v.get("name", "?") for v in data["variants"]]
            raise ValueError(
                f"{path} contient plusieurs configurations : ajouter --matrix a `ragbench run`, "
                f"ou en designer une, par exemple {path}:{names[0]} (disponibles : "
                f"{', '.join(names)})"
            )
        return cls.model_validate(data)

    @classmethod
    def matrix_from_yaml(cls, path: str | Path) -> list[PipelineConfig]:
        """Charge un fichier d'experience : une base + une liste de variantes.

        Format attendu :

            base:
              name: baseline
              retrieval: {top_k: 5}
            variants:
              - name: top_k_10
                retrieval: {top_k: 10}

        Chaque variante est fusionnee (merge profond) sur la base, ce qui
        evite de reecrire la config entiere pour changer un parametre.
        """
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        base = data.get("base", {})
        variants = data.get("variants") or [{}]
        return [cls.model_validate(_deep_merge(base, v)) for v in variants]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out
