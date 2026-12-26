import threading

import pytest

from distriml.common.config import load_config
from distriml.common.errors import ContractError
from distriml.common.messages import Hello, HelloReply, NodeInfo, Role
from distriml.common.transport import TransportError
from distriml.discovery.discovery import Discovery
from distriml.discovery.sources import SeedSource


def node(node_id, role=Role.DB, address="x:1", cluster="distriml", incarnation="i1"):
    return NodeInfo(node_id, role, cluster, incarnation, address)


class Network:
    """Transporte falso: dirección -> nodo que contesta."""

    def __init__(self):
        self.nodes = {}

    def post_json(self, address, path, body, timeout_s=None):
        if address not in self.nodes:
            raise TransportError("sin respuesta")
        return HelloReply(self.nodes[address]).to_dict()


@pytest.fixture
def net():
    return Network()


def make(tmp_path, net, seeds=("a:1", "b:1")):
    cfg = load_config(data_dir=tmp_path, t_disc_ms=20)
    return Discovery(cfg, node("w1", Role.WORKER, "w1:1"), transport=net, sources=[SeedSource(seeds)])


def test_nobody_answers(tmp_path, net):
    discovery = make(tmp_path, net)
    assert discovery.run_round() == 0
    assert discovery.any_db() is None


def test_finds_dbs_rotates_and_skips_the_unreachable(tmp_path, net):
    net.nodes = {"a:1": node("db1"), "b:1": node("db2")}
    discovery = make(tmp_path, net)
    discovery.run_round()
    assert [n.node_id for n in discovery.peers(Role.DB)] == ["db1", "db2"]
    assert {discovery.any_db().node_id, discovery.any_db().node_id} == {"db1", "db2"}
    discovery.mark_unreachable("a:1")
    assert {discovery.any_db().node_id, discovery.any_db().node_id} == {"db2"}
    discovery.run_round()                       # db1 vuelve a contestar
    assert {discovery.any_db().node_id, discovery.any_db().node_id} == {"db1", "db2"}


def test_other_cluster_is_ignored_and_rejected(tmp_path, net):
    net.nodes = {"a:1": node("db1", cluster="otro")}
    discovery = make(tmp_path, net)
    discovery.run_round()
    assert discovery.peers() == []
    with pytest.raises(ContractError) as info:
        discovery.handle_hello(Hello(node("db1", cluster="otro")))
    assert info.value.status == 409


def test_cache_works_without_dns_or_seeds(tmp_path, net):
    net.nodes = {"a:1": node("db1")}
    make(tmp_path, net).run_round()
    restarted = make(tmp_path, net, seeds=())
    restarted.run_round()
    assert restarted.address_of("db1") == "a:1"


def test_address_change_and_reuse(tmp_path, net):
    net.nodes = {"a:1": node("db1")}
    discovery = make(tmp_path, net)
    seen = []
    discovery.on_peer_found(lambda n: seen.append((n.node_id, n.address)))
    discovery.run_round()
    net.nodes = {"a:1": node("db2"), "b:1": node("db1")}
    discovery.run_round()
    assert discovery.address_of("db1") == "b:1"
    assert discovery.address_of("db2") == "a:1"
    assert seen[0] == ("db1", "a:1")
    assert sorted(seen[1:]) == [("db1", "b:1"), ("db2", "a:1")]


def test_two_addresses_for_one_node_do_not_flap(tmp_path, net):
    net.nodes = {"a:1": node("db1"), "b:1": node("db1")}
    discovery = make(tmp_path, net)
    seen = []
    discovery.on_peer_found(seen.append)
    for _ in range(3):
        discovery.run_round()
    assert len(seen) == 1


def test_who_greets_is_probed(tmp_path, net):
    discovery = make(tmp_path, net, seeds=())
    reply = discovery.handle_hello(Hello(node("db3", address="c:1")))
    assert reply.responder.node_id == "w1"
    assert discovery.peers() == []
    net.nodes = {"c:1": node("db3")}
    discovery.run_round()
    assert discovery.address_of("db3") == "c:1"


def test_thread_retries_until_a_node_appears(tmp_path, net):
    discovery = make(tmp_path, net)
    found = threading.Event()
    discovery.on_peer_found(lambda n: found.set())
    discovery.start()
    try:
        net.nodes = {"a:1": node("db1")}
        assert found.wait(5)
    finally:
        discovery.stop()