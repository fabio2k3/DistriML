import pytest
from fastapi.testclient import TestClient

from distriml.common.artifacts import ArtifactStore
from distriml.common.config import load_config
from distriml.common.ids import sha256_hex
from distriml.common.messages import NodeInfo, Role
from distriml.db.node import DBNode
from distriml.db.peer_api import create_db_app
from distriml.discovery.discovery import Discovery


@pytest.fixture
def http(tmp_path):
    cfg = load_config(node_id="db1", data_dir=tmp_path)
    me = NodeInfo("db1", Role.DB, "distriml", "i1", "db1:8080")
    node = DBNode(cfg, Discovery(cfg, me, sources=[]), store=ArtifactStore(tmp_path))
    return TestClient(create_db_app(node))


def test_put_get_head(http):
    sha = sha256_hex(b"hola")
    path = f"/artifacts/{sha}"
    assert http.head(path).status_code == 404
    assert http.put(path, content=b"hola").json() == {"stored": True}
    assert http.put(path, content=b"hola").json() == {"stored": False}
    assert http.get(path).content == b"hola"
    assert http.head(path).status_code == 200


def test_errors_follow_the_contract(http):
    missing = http.get(f"/artifacts/{sha256_hex(b'nada')}")
    assert (missing.status_code, missing.json()["error"]["reason"]) == (503, "artifact_unavailable")
    wrong = http.put(f"/artifacts/{sha256_hex(b'otro')}", content=b"hola")
    assert (wrong.status_code, wrong.json()["error"]["reason"]) == (400, "hash_mismatch")
    assert http.get("/artifacts/no-es-un-hash").status_code == 400
