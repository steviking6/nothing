"""Authentification par clé et limites de requêtes de l'API (chaîne et horloge factices, aucun appel réseau)."""

import dataclasses

import pytest
from fastapi.testclient import TestClient

from rag_chain.api.app import create_app
from rag_chain.api.security import RateLimiter, SecuritySettings, security_from_env
from rag_chain.generation import Answer, Citation

ALICE, BOB = "a" * 32, "b" * 32
SETTINGS = SecuritySettings(api_keys={"alice": ALICE, "bob": BOB}, per_client_per_minute=2, total_per_day=3)
QUESTION = {"question": "Question ?"}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class FakeChain:
    def __init__(self, error=None):
        self.calls = 0
        self.error = error

    def invoke(self, question):
        self.calls += 1
        if self.error:
            raise self.error
        return Answer(text="Réponse.", citations=(Citation("a.pdf", 1),), answerable=True)


def client_for(chain, settings=SETTINGS):
    return TestClient(create_app(lambda: chain, security_factory=lambda: settings))


def ask(client, key=ALICE, payload=QUESTION):
    return client.post("/ask", json=payload, headers={"X-API-Key": key} if key is not None else {})


# --- authentification --------------------------------------------------------------------------

@pytest.mark.parametrize("key", [None, "", "fausse", ALICE[:-1], ALICE + "a", "é"])
def test_cle_absente_ou_fausse_refusee_sans_appeler_la_chaine(key):
    chain = FakeChain()
    with client_for(chain) as client:
        r = ask(client, key.encode() if key else key)
    assert r.status_code == 401
    assert ALICE not in r.text
    assert chain.calls == 0


@pytest.mark.parametrize("key", [ALICE, BOB])
def test_chaque_cle_valide_est_acceptee(key):
    with client_for(FakeChain()) as client:
        assert ask(client, key).status_code == 200


def test_sans_cle_une_question_invalide_donne_401():
    with client_for(FakeChain()) as client:
        assert ask(client, None, {"question": ""}).status_code == 401


def test_health_reste_public():
    # Le HEALTHCHECK du conteneur n'a pas de clé.
    with client_for(FakeChain()) as client:
        assert client.get("/health").status_code == 200


# --- limites sur /ask --------------------------------------------------------------------------

def test_limite_par_client():
    chain = FakeChain()
    with client_for(chain) as client:
        codes = [ask(client).status_code for _ in range(3)]
        refused = ask(client)
        other = ask(client, BOB)
    assert codes == [200, 200, 429]
    assert 1 <= int(refused.headers["Retry-After"]) <= 60
    assert other.status_code == 200   # la limite d'alice ne bloque pas bob
    assert chain.calls == 3


def test_limite_totale_tous_clients_confondus():
    # Le quota Gemini est par clé Google, donc partagé par tous les clients.
    chain = FakeChain()
    with client_for(chain) as client:
        codes = [ask(client, k).status_code for k in (ALICE, ALICE, BOB, BOB)]
    assert codes == [200, 200, 200, 429]
    assert chain.calls == 3


def test_une_question_invalide_ne_consomme_pas_la_limite():
    with client_for(FakeChain()) as client:
        assert [ask(client, payload={"question": ""}).status_code for _ in range(4)] == [422] * 4
        assert ask(client).status_code == 200


def test_une_panne_consomme_la_limite():
    # L'appel à Gemini a pu avoir lieu : le compter évite les relances en boucle.
    with client_for(FakeChain(RuntimeError("quota"))) as client:
        assert [ask(client).status_code for _ in range(3)] == [503, 503, 429]


# --- limiteur ----------------------------------------------------------------------------------

def test_la_fenetre_glisse():
    clock = Clock()
    limiter = RateLimiter(SETTINGS, clock=clock)
    assert limiter.check("alice") is None
    clock.now += 30
    assert limiter.check("alice") is None
    assert limiter.check("alice") == 30
    clock.now += 29.5
    assert limiter.check("alice") == 1    # arrondi au-dessus : jamais 0
    clock.now += 0.5
    assert limiter.check("alice") is None
    assert limiter.check("alice") == 30


def test_un_refus_ne_consomme_rien():
    clock = Clock()
    limiter = RateLimiter(SETTINGS, clock=clock)
    limiter.check("alice"), limiter.check("alice")
    for _ in range(10):
        assert limiter.check("alice") is not None
    assert limiter.check("bob") is None       # 3e requête du total : les refus n'ont pas été comptés
    assert limiter.check("bob") == 86_400     # total atteint
    clock.now += 86_400
    assert limiter.check("bob") is None


# --- réglages ----------------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"api_keys": {}},
    {"api_keys": {"alice": "courte"}},
    {"api_keys": {"": ALICE}},
    {"api_keys": {"alice": ALICE, "bob": ALICE}},
    {"per_client_per_minute": 0},
    {"total_per_day": 0},
])
def test_reglages_incoherents_refuses(kwargs):
    with pytest.raises(ValueError) as error:
        dataclasses.replace(SETTINGS, **kwargs)
    assert ALICE not in str(error.value) and "courte" not in str(error.value)


def test_les_cles_n_apparaissent_pas_dans_le_repr():
    assert ALICE not in repr(SETTINGS)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)   # ne pas lire le vrai .env
    for name in ("RAG_API_KEYS", "RAG_RATE_LIMIT_PER_MINUTE", "RAG_RATE_LIMIT_PER_DAY"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_lecture_de_l_environnement(env):
    env.setenv("RAG_API_KEYS", f" alice:{ALICE} , bob:{BOB},")
    env.setenv("RAG_RATE_LIMIT_PER_MINUTE", "7")
    env.setenv("RAG_RATE_LIMIT_PER_DAY", "70")
    s = security_from_env()
    assert s.api_keys == {"alice": ALICE, "bob": BOB}
    assert (s.per_client_per_minute, s.total_per_day) == (7, 70)


def test_limites_par_defaut(env):
    env.setenv("RAG_API_KEYS", f"alice:{ALICE}")
    s = security_from_env()
    assert (s.per_client_per_minute, s.total_per_day) == (10, 500)


@pytest.mark.parametrize("value", [None, "", ALICE, f"alice:{ALICE},alice:{BOB}"])
def test_cles_absentes_ou_mal_formees_refusees(env, value):
    if value is not None:
        env.setenv("RAG_API_KEYS", value)
    with pytest.raises(ValueError) as error:
        security_from_env()
    assert "RAG_API_KEYS" in str(error.value) and ALICE not in str(error.value)


def test_l_application_servie_ne_demarre_pas_sans_cle(env):
    # Oublier la clé ne doit pas ouvrir l'API, et on le sait avant de payer la construction de l'index.
    import rag_chain.api.app as app_module

    built = []
    env.setattr(app_module, "build_retriever", lambda pdf_dir: built.append(pdf_dir))
    env.setattr(app_module, "generation_llm", lambda: "llm")
    with pytest.raises(ValueError):
        with TestClient(app_module.app):
            pass
    assert built == []
