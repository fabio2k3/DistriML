import pytest

from distriml.common.config import load_config
from distriml.common.errors import ContractError, unavailable
from distriml.common.ids import sha256_hex
from distriml.common.messages import HelloReply, NodeInfo, Role
from distriml.common.routes import NODE_HELLO
from distriml.common.transport import TransportError
from distriml.discovery.discovery import Discovery
from distriml.discovery.sources import SeedSource
from distriml.worker.remote_db import RemoteDB

DATA = b"modelo"
SHA = sha256_hex(DATA)


class Cluster:
    """Transporte falso: cada dirección es una DB con su comportamiento."""

    def __init__(self):
        self.behaviour = {"a:1": "ok", "b:1": "ok"}     # ok | down | no_ca | missing | corrupt | conflict
        self.calls = []

    def _serve(self, address):
        self.calls.append(address)
        kind = self.behaviour[address]
        if kind == "down":
            raise TransportError("caída")
        if kind == "no_ca":
            raise unavailable("no_ca")
        if kind == "conflict":
            raise ContractError(409, "conflicto")
        return kind

    def post_json(self, address, path, body, timeout_s=None):
        if path == NODE_HELLO:
            if self.behaviour[address] == "down":
                raise TransportError("caída")
            node_id = "db-" + address[0]
            return HelloReply(NodeInfo(node_id, Role.DB, "distriml", "i1", address)).to_dict()
        self._serve(address)
        return {"result": "OK"}

    def put_bytes(self, address, path, data, timeout_s=None):
        self._serve(address)
        return {"stored": True}

    def get_bytes(self, address, path, timeout_s=None):
        kind = self._serve(address)
        if kind == "missing":
            raise unavailable("artifact_unavailable")
        return b"basura" if kind == "corrupt" else DATA


@pytest.fixture
def cluster():
    return Cluster()


@pytest.fixture
def db(tmp_path, cluster):
    cfg = load_config(data_dir=tmp_path)
    me = NodeInfo("w1", Role.WORKER, "distriml", "i1", "w1:1")
    discovery = Discovery(cfg, me, transport=cluster, sources=[SeedSource(("a:1", "b:1"))])
    discovery.run_round()
    return RemoteDB(cfg, discovery, cluster)


def test_keeps_the_same_db(db, cluster):
    for _ in range(3):
        assert db.renew_lease("w1", "t1") == "OK"
    assert len(set(cluster.calls)) == 1


def test_switches_when_the_db_falls(db, cluster):
    db.renew_lease("w1", "t1")
    used = cluster.calls[0]
    cluster.behaviour[used] = "down"
    assert db.renew_lease("w1", "t1") == "OK"
    assert cluster.calls[-1] != used


def test_no_db_left_is_no_ca(db, cluster):
    cluster.behaviour = {"a:1": "down", "b:1": "down"}
    with pytest.raises(ContractError) as info:
        db.renew_lease("w1", "t1")
    assert (info.value.status, info.value.reason) == (503, "no_ca")


def test_no_ca_tries_every_db_once(db, cluster):
    cluster.behaviour = {"a:1": "no_ca", "b:1": "no_ca"}
    with pytest.raises(ContractError):
        db.renew_lease("w1", "t1")
    assert sorted(cluster.calls) == ["a:1", "b:1"]
    cluster.behaviour["b:1"] = "ok"
    assert db.renew_lease("w1", "t1") == "OK"


def test_other_errors_are_not_retried(db, cluster):
    cluster.behaviour = {"a:1": "conflict", "b:1": "conflict"}
    with pytest.raises(ContractError):
        db.renew_lease("w1", "t1")
    assert len(cluster.calls) == 1


@pytest.mark.parametrize("bad", ["missing", "corrupt"])
def test_artifact_is_looked_for_in_every_db(db, cluster, bad):
    db.renew_lease("w1", "t1")
    cluster.behaviour[cluster.calls[0]] = bad
    assert db.get_artifact(SHA) == DATA


def test_artifact_nowhere(db, cluster):
    cluster.behaviour = {"a:1": "missing", "b:1": "missing"}
    with pytest.raises(ContractError) as info:
        db.get_artifact(SHA)
    assert info.value.reason == "artifact_unavailable"