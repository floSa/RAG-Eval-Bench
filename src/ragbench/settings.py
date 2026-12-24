"""Configuration d'infrastructure — deliberement separee de PipelineConfig.

Distinction a tenir : ce qui est ici ne change *pas* un resultat
d'evaluation (adresse de la base, URL du serveur d'inference, niveau de
concurrence). Ce qui change un resultat vit dans config.PipelineConfig et
entre dans le hash. Melanger les deux rend les runs incomparables.

Le niveau de concurrence est la seule zone grise : il n'affecte pas les
scores, mais il affecte la duree — donc les metriques de latence, qui ne
doivent jamais etre comparees entre deux runs de concurrence differente.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv() -> None:
    """Charge `.env` (racine du depot) sans ecraser l'environnement existant."""
    path = Path(__file__).resolve().parents[2] / ".env"
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # --- Base de donnees -------------------------------------------------
    db_host: str = field(default_factory=lambda: _env("DB_HOST", "localhost"))
    db_port: int = field(default_factory=lambda: int(_env("DB_PORT", "5432")))
    db_user: str = field(default_factory=lambda: _env("DB_USER", "postgres"))
    db_password: str = field(default_factory=lambda: _env("DB_PASSWORD", "postgres"))
    db_name: str = field(default_factory=lambda: _env("DB_NAME", "ragbench"))

    # --- Serveur d'inference --------------------------------------------
    # Une seule URL, OpenAI-compatible : le service LLM central (LiteLLM,
    # http://127.0.0.1:8080/v1 depuis l'hote, http://llm-central:8080/v1 dans
    # llm-net). Cle obligatoire (cle propre, cle.sh creer) dans .env.
    llm_base_url: str = field(
        default_factory=lambda: _env("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    )
    # Jamais vide : le client OpenAI refuse de se construire sans cle, et
    # `doctor` plantait au lieu de dire que la cle manque. Un serveur local
    # sans authentification ignore cette valeur.
    llm_api_key: str = field(
        default_factory=lambda: _env("LLM_API_KEY", "") or "LLM_API_KEY-absente"
    )

    # Nombre d'appels LLM simultanes. Demander plus que ce que le service
    # central absorbe ne fait que remplir sa file d'attente.
    llm_concurrency: int = field(default_factory=lambda: int(_env("LLM_CONCURRENCY", "4")))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_S", "180")))
    llm_max_retries: int = field(default_factory=lambda: int(_env("LLM_MAX_RETRIES", "3")))

    # Threads du cross-encoder local (ONNX Runtime). Par defaut il prend tous
    # les coeurs ; sur un processeur hybride, 6 a 8 threads vont plus vite que
    # 16 (1,9 s contre 2,5 s pour 50 passages, mesure sur Core Ultra 7), et
    # laissent des coeurs au serveur d'inference.
    rerank_threads: int = field(default_factory=lambda: int(_env("RERANK_THREADS", "6")))

    @property
    def dsn(self) -> str:
        return (
            f"postgresql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def safe_dsn(self) -> str:
        """DSN affichable : sans le mot de passe."""
        return f"postgresql://{self.db_user}:***@{self.db_host}:{self.db_port}/{self.db_name}"

    @property
    def admin_dsn(self) -> str:
        """DSN sur la base `postgres`, pour creer la base cible."""
        return (
            f"postgresql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/postgres"
        )


settings = Settings()
