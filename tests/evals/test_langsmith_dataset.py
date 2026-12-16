"""Conversion des jeux locaux en exemples LangSmith et synchronisation (client factice, aucun appel réseau)."""

import json
import uuid
from types import SimpleNamespace

import pytest

from evals.langsmith_dataset import golden_examples, load_jsonl, sync_dataset, unanswerable_examples

GOLDEN = [
    {"question": "Q1 ?", "reference_answer": "R1", "source": "a.pdf", "pages": [3]},
    {"question": "Q2 ?", "reference_answer": "R2", "source": "b.pdf", "pages": [1, 2]},
]


def test_golden_examples():
    assert golden_examples(GOLDEN) == [
        {"inputs": {"question": "Q1 ?"},
         "outputs": {"reference_answer": "R1", "source": "a.pdf", "pages": [3]},
         "metadata": {"source": "a.pdf"}},
        {"inputs": {"question": "Q2 ?"},
         "outputs": {"reference_answer": "R2", "source": "b.pdf", "pages": [1, 2]},
         "metadata": {"source": "b.pdf"}},
    ]


def test_golden_examples_ignore_les_champs_inconnus():
    [ex] = golden_examples([{**GOLDEN[0], "note": "brouillon"}])
    assert "note" not in ex["outputs"] and "note" not in ex["metadata"]


def test_unanswerable_examples():
    items = [{"question": "Capitale ?", "kind": "hors sujet"}, {"question": "Kalman ?"}]
    assert unanswerable_examples(items) == [
        {"inputs": {"question": "Capitale ?"}, "outputs": {"answerable": False}, "metadata": {"kind": "hors sujet"}},
        {"inputs": {"question": "Kalman ?"}, "outputs": {"answerable": False}, "metadata": {"kind": ""}},
    ]


def test_load_jsonl_ignore_les_lignes_vides(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text(json.dumps(GOLDEN[0]) + "\n\n" + json.dumps(GOLDEN[1], ensure_ascii=False) + "\n", encoding="utf-8")
    assert load_jsonl(path) == GOLDEN


class FakeClient:
    """Imite le sous-ensemble de `langsmith.Client` utilisé par `sync_dataset`."""

    def __init__(self, existing: dict[str, list[dict]] | None = None):
        self.datasets = {}
        self.examples = {}
        self.deleted: list = []
        self.created: list = []
        for name, examples in (existing or {}).items():
            ds = self.create_dataset(name)
            self._add(ds.id, examples)
        self.created.clear()

    def has_dataset(self, *, dataset_name):
        return dataset_name in self.datasets

    def read_dataset(self, *, dataset_name):
        return self.datasets[dataset_name]

    def create_dataset(self, dataset_name, *, description=None):
        ds = SimpleNamespace(id=uuid.uuid4(), name=dataset_name, description=description)
        self.datasets[dataset_name] = ds
        self.examples[ds.id] = []
        self.created.append(("dataset", dataset_name))
        return ds

    def _add(self, dataset_id, examples):
        for ex in examples:
            self.examples[dataset_id].append(SimpleNamespace(id=uuid.uuid4(), inputs=ex["inputs"],
                                                             outputs=ex["outputs"], metadata=ex.get("metadata")))

    def list_examples(self, *, dataset_id):
        return iter(list(self.examples[dataset_id]))

    def create_examples(self, *, dataset_id, examples):
        self.created.append(("examples", len(examples)))
        self._add(dataset_id, examples)

    def delete_examples(self, example_ids):
        self.deleted.extend(example_ids)
        for ds_id, exs in self.examples.items():
            self.examples[ds_id] = [e for e in exs if e.id not in set(example_ids)]


def test_sync_cree_le_dataset_s_il_n_existe_pas():
    client = FakeClient()
    status = sync_dataset(client, "golden", golden_examples(GOLDEN), description="doré")
    assert status == "created"
    ds = client.datasets["golden"]
    assert ds.description == "doré"
    assert [e.inputs for e in client.examples[ds.id]] == [{"question": "Q1 ?"}, {"question": "Q2 ?"}]


def test_sync_ne_touche_a_rien_si_le_contenu_est_identique():
    # Une nouvelle version LangSmith pour un contenu identique brouillerait l'historique des expériences.
    client = FakeClient({"golden": golden_examples(GOLDEN)})
    assert sync_dataset(client, "golden", golden_examples(list(reversed(GOLDEN)))) == "unchanged"
    assert client.created == [] and client.deleted == []


def test_sync_remplace_les_exemples_si_le_contenu_change():
    client = FakeClient({"golden": golden_examples(GOLDEN)})
    old_ids = [e.id for e in client.examples[client.datasets["golden"].id]]
    changed = [GOLDEN[0], {**GOLDEN[1], "reference_answer": "R2 corrigée"}]
    assert sync_dataset(client, "golden", golden_examples(changed)) == "updated"
    remaining = client.examples[client.datasets["golden"].id]
    assert sorted(map(str, client.deleted)) == sorted(map(str, old_ids))
    assert [e.outputs["reference_answer"] for e in remaining] == ["R1", "R2 corrigée"]


def test_sync_detecte_un_changement_de_metadonnees():
    client = FakeClient({"golden": golden_examples(GOLDEN)})
    changed = golden_examples(GOLDEN)
    changed[0]["metadata"] = {"source": "autre.pdf"}
    assert sync_dataset(client, "golden", changed) == "updated"


def test_sync_refuse_un_jeu_vide():
    with pytest.raises(ValueError):
        sync_dataset(FakeClient(), "golden", [])


def test_sync_ignore_l_ordre_renvoye_par_langsmith():
    # LangSmith ne garantit pas l'ordre de `list_examples` : le dataset distant peut revenir dans un autre ordre.
    client = FakeClient({"golden": golden_examples(list(reversed(GOLDEN)))})
    assert sync_dataset(client, "golden", golden_examples(GOLDEN)) == "unchanged"


class SplitAddingClient(FakeClient):
    """Comme LangSmith : chaque exemple stocké reçoit `dataset_split: ["base"]` dans ses métadonnées."""

    def _add(self, dataset_id, examples):
        super()._add(dataset_id, [{**ex, "metadata": {**(ex.get("metadata") or {}), "dataset_split": ["base"]}}
                                  for ex in examples])


def test_sync_ignore_le_split_ajoute_par_langsmith():
    client = SplitAddingClient({"golden": golden_examples(GOLDEN)})
    assert sync_dataset(client, "golden", golden_examples(GOLDEN)) == "unchanged"


def test_sync_detecte_un_changement_de_split():
    # Un split choisi localement fait partie du contenu : le changer doit réécrire le dataset.
    examples = golden_examples(GOLDEN)
    client = SplitAddingClient({"golden": examples})
    examples[0]["metadata"] = {**examples[0]["metadata"], "dataset_split": ["test"]}
    assert sync_dataset(client, "golden", examples) == "updated"
