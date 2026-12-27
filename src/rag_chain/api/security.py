"""Accès à l'API : authentification par clé et limites de requêtes.

- Une clé **par client** (en-tête `X-API-Key`), pour limiter et révoquer chacun séparément.
- Deux limites, en fenêtre glissante : par client et par minute, et au total sur 24 h. La seconde protège le
  quota Gemini, qui est compté par clé Google et donc partagé par tous les clients.

Limite connue : les compteurs sont en mémoire. Ils repartent de zéro au redémarrage, et chaque instance ou
worker a les siens. Avec plusieurs instances, il faudrait un stockage partagé (Redis, par exemple).
"""

import hmac
import math
import os
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from threading import Lock
from typing import Annotated

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

MIN_KEY_CHARS = 32
MINUTE = 60
DAY = 86_400


@dataclass(frozen=True)
class SecuritySettings:
    api_keys: Mapping[str, str] = field(repr=False)   # nom du client -> clé
    per_client_per_minute: int = 10
    total_per_day: int = 500

    def __post_init__(self) -> None:
        # Les messages ne citent jamais une clé : ils finissent dans les logs.
        if not self.api_keys:
            raise ValueError("Aucune clé d'API : définir RAG_API_KEYS (nom:clé, séparés par des virgules)")
        if not all(self.api_keys):
            raise ValueError("RAG_API_KEYS : chaque clé doit avoir un nom de client")
        if any(len(key) < MIN_KEY_CHARS for key in self.api_keys.values()):
            raise ValueError(f"RAG_API_KEYS : une clé doit faire au moins {MIN_KEY_CHARS} caractères")
        if len(set(self.api_keys.values())) < len(self.api_keys):
            raise ValueError("RAG_API_KEYS : deux clients ont la même clé")
        if self.per_client_per_minute <= 0 or self.total_per_day <= 0:
            raise ValueError("Les limites de requêtes doivent être strictement positives")


def security_from_env() -> SecuritySettings:
    """Réglages lus dans l'environnement (ou `.env` en local). Sans clé valide : ValueError."""
    from dotenv import load_dotenv

    load_dotenv()
    keys: dict[str, str] = {}
    for entry in filter(None, (e.strip() for e in os.environ.get("RAG_API_KEYS", "").split(","))):
        name, separator, key = (part.strip() for part in entry.partition(":"))
        if not separator or name in keys:
            raise ValueError("RAG_API_KEYS : format attendu nom:clé,nom:clé, avec des noms uniques")
        keys[name] = key
    return SecuritySettings(
        api_keys=keys,
        per_client_per_minute=int(os.environ.get("RAG_RATE_LIMIT_PER_MINUTE") or 10),
        total_per_day=int(os.environ.get("RAG_RATE_LIMIT_PER_DAY") or 500),
    )


class RateLimiter:
    def __init__(self, settings: SecuritySettings, clock: Callable[[], float] = time.monotonic):
        self._settings = settings
        self._clock = clock
        self._lock = Lock()   # /ask s'exécute dans plusieurs threads
        self._clients: dict[str, deque[float]] = {name: deque() for name in settings.api_keys}
        self._total: deque[float] = deque()

    def check(self, client: str) -> int | None:
        """Compte la requête et renvoie None, ou renvoie les secondes à attendre sans la compter."""
        with self._lock:
            now = self._clock()
            mine = self._clients[client]
            for calls, limit, window in (
                (mine, self._settings.per_client_per_minute, MINUTE),
                (self._total, self._settings.total_per_day, DAY),
            ):
                while calls and now - calls[0] >= window:
                    calls.popleft()
                if len(calls) >= limit:
                    return max(1, math.ceil(calls[0] + window - now))
            mine.append(now)
            self._total.append(now)
            return None


_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def authenticate(request: Request, key: Annotated[str | None, Security(_header)]) -> str | None:
    """Nom du client, ou 401. None si l'application a été créée sans sécurité (tests)."""
    settings: SecuritySettings | None = request.app.state.security
    if settings is None:
        return None
    given = (key or "").encode()
    client = None
    for name, expected in settings.api_keys.items():
        # Temps constant, sans sortie anticipée : la durée ne révèle rien sur les clés.
        if hmac.compare_digest(given, expected.encode()):
            client = name
    if client is None:
        raise HTTPException(status_code=401, detail="Clé d'API absente ou invalide")
    return client


def owner_of(client: str | None) -> str:
    """Propriétaire des documents importés : le nom du client, conservé si sa clé change."""
    return client or "local"


def enforce_limit(request: Request, client: str | None) -> None:
    """Compte la requête de `client`, ou 429 avec `Retry-After`."""
    if client is None:
        return
    wait = request.app.state.limiter.check(client)
    if wait is not None:
        raise HTTPException(status_code=429, detail="Trop de requêtes", headers={"Retry-After": str(wait)})
