"""Faux service LLM, compatible OpenAI, sans modele ni carte graphique.

Sert aux tests d'integration et a essayer le banc sans service central :

    uv run python tests/faux_llm.py 18599
    LLM_BASE_URL=http://127.0.0.1:18599/v1 LLM_API_KEY=x uv run ragbench doctor

- embeddings : sac de mots projete dans 256 cases, donc deterministe et
  sensible au vocabulaire commun ;
- chat : recopie la phrase du contexte qui partage le plus de mots avec la
  question, ou refuse si elle en partage trop peu.

`bruit` rend une reponse sur N differente d'un appel a l'autre, `en_panne`
renvoie des erreurs (503, ou le code donne).
"""

from __future__ import annotations

import json
import math
import re
import sys
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MOTS_OUTILS = set(
    "the a an of to in on at is was are were what which who whom does do did has have "
    "and or for by with from that this it its question answer context using only below".split()
)


def mots(texte: str) -> list[str]:
    return [m for m in re.findall(r"[a-z0-9]+", texte.lower()) if m not in MOTS_OUTILS]


def vecteur(texte: str, dim: int = 256) -> list[float]:
    v = [0.0] * dim
    for m in mots(texte):
        v[zlib.crc32(m.encode()) % dim] += 1.0
    norme = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norme for x in v]


def repondre(prompt: str) -> str:
    contexte, _, reste = prompt.partition("\nQuestion:")
    question = set(mots(reste))
    phrases = [
        p for p in re.split(r"(?<=[.])\s+|\n+", contexte.partition("Context:")[2]) if p.strip()
    ]
    if not phrases or not question:
        return "INSUFFICIENT_CONTEXT"
    commun, _, phrase = max(
        (len(question & set(mots(p))), -i, p) for i, p in enumerate(phrases)
    )
    return phrase if commun >= max(2, len(question) // 2) else "INSUFFICIENT_CONTEXT"


class FauxLLM(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = 0) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.en_panne: bool | int = False
        self.panne_apres: int | None = None
        self.muet = False
        self.bruit = 0
        self.appels = 0
        self.modele_servi = "faux-1"

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"

    def demarrer(self) -> FauxLLM:
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self


class _Handler(BaseHTTPRequestHandler):
    server: FauxLLM

    def log_message(self, *_):
        pass

    def _rendre(self, corps: dict, code: int = 200) -> None:
        brut = json.dumps(corps).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(brut)))
        self.end_headers()
        self.wfile.write(brut)

    def do_GET(self):
        self._rendre({"object": "list", "data": [
            {"id": m, "object": "model", "created": 0, "owned_by": "faux"}
            for m in ("chat", "embed")
        ]})

    def do_POST(self):
        corps = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.appels += 1
        if self.server.panne_apres is not None:
            self.server.panne_apres -= 1
            self.server.en_panne = self.server.panne_apres < 0
        if self.server.en_panne:
            code = 503 if self.server.en_panne is True else self.server.en_panne
            return self._rendre({"error": {"message": "service arrete"}}, code)
        if self.path.endswith("/embeddings"):
            textes = corps["input"] if isinstance(corps["input"], list) else [corps["input"]]
            return self._rendre({
                "object": "list", "model": corps["model"],
                "data": [{"object": "embedding", "index": i, "embedding": vecteur(t)}
                         for i, t in enumerate(textes)],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            })
        texte = repondre(corps["messages"][-1]["content"])
        if self.server.bruit and self.server.appels % self.server.bruit == 0:
            texte = "Something else entirely"
        if self.server.muet:
            texte = ""
        return self._rendre({
            "id": "x", "object": "chat.completion", "created": 0, "model": self.server.modele_servi,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": texte}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })


if __name__ == "__main__":
    serveur = FauxLLM(int(sys.argv[1]) if len(sys.argv) > 1 else 18599)
    print(serveur.url, flush=True)
    serveur.serve_forever()
