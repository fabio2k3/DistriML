import pytest

from distriml.common import algorithms, catalog, dataset
from distriml.common.artifacts import ArtifactStore
from distriml.common.config import load_config
from distriml.common.errors import ContractError
from distriml.common.ids import sha256_hex
from distriml.db.inference import InferenceService

DATA = b"a,b,etiqueta\n0,0,no\n0,1,no\n5,5,si\n6,5,si\n"
MODEL_DEF = next(m for m in catalog.list_definitions() if m["algorithm"] == "nearest_centroid")["model_def_id"]


class State:
    def __init__(self, sha):
        self.version = {"version_id": "v1", "version": 1, "canonical": True, "sha256": sha}

    def model(self, model_id):
        return {"model_def_id": MODEL_DEF} if model_id == "m1" else None

    def model_client(self, model_id):
        return "ana"

    def model_versions(self, model_id):
        return [self.version]


class Node:
    def __init__(self, path, node_id="db1"):
        meta = dataset.analyze(DATA)
        X, y, names = dataset._read(DATA)
        model = algorithms.init_state("nearest_centroid", {}, meta, names)
        algorithms.train_batch(model, "nearest_centroid", (X - meta.feature_mean) / meta.feature_std, y)
        blob = algorithms.serialize_state(model)
        self.cfg = load_config(data_dir=path)
        self.node_id, self.incarnation = node_id, "i1"
        self.store = ArtifactStore(path)
        self.store.put(sha256_hex(blob), blob)
        self.state = State(sha256_hex(blob))


def service(path, node_id="db1"):
    path.mkdir(exist_ok=True)
    return InferenceService(Node(path, node_id), now_ms=lambda: 120_000)


def ask(inference, features=(5, 5), client="ana", model="m1", **kwargs):
    return inference.predict(client, model, {"features": list(features)}, **kwargs)


def test_predict_answers_with_the_class_name(tmp_path):
    inference = service(tmp_path)
    assert ask(inference)["label"] == "si"
    assert ask(inference, (0, 0), version=1)["label"] == "no"
    assert ask(inference, version_id="v1")["version_id"] == "v1"


@pytest.mark.parametrize("kwargs,status", [
    ({"client": "otro"}, 404), ({"model": "m2"}, 404), ({"version_id": "v9"}, 404), ({"version": 2}, 404),
    ({"features": (1,)}, 400),
])
def test_bad_requests_are_not_counted(tmp_path, kwargs, status):
    inference = service(tmp_path)
    with pytest.raises(ContractError) as info:
        ask(inference, **kwargs)
    assert info.value.status == status
    assert inference.model_stats("ana", "m1", None, None, None)["total_calls"] == 0


def test_stats_merge_is_idempotent_and_survives_restart(tmp_path):
    one, two = service(tmp_path / "1"), service(tmp_path / "2", "db2")
    ask(one)
    ask(two)
    ask(two)
    for _ in range(2):
        one.merge_stats(two.stats_delta())
    assert one.model_stats("ana", "m1", None, None, None)["total_calls"] == 3
    restarted = service(tmp_path / "1")
    ask(restarted)
    stats = restarted.model_stats("ana", "m1", None, 2, 2)
    assert stats["total_calls"] == 4 and [m["minute"] for m in stats["por_minuto"]] == [2]
    assert restarted.model_stats("ana", "m1", None, 3, None)["total_calls"] == 0
