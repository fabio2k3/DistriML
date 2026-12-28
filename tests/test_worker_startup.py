import json
import signal
import threading

import pytest

from distriml.common.bootstrap import load_identity, run_until_signal
from distriml.common.config import load_config
from distriml.common.messages import Hello, NodeInfo, Role


def test_identity_is_kept_until_the_disk_is_erased(tmp_path):
    cfg = load_config(node_id="w1", data_dir=tmp_path, advertise_address="w1:8080")
    first = load_identity(cfg, Role.WORKER)
    assert load_identity(cfg, Role.WORKER) == first
    (tmp_path / "node.json").unlink()
    assert load_identity(cfg, Role.WORKER).incarnation != first.incarnation


def test_identity_needs_a_node_id_and_its_own_disk(tmp_path):
    with pytest.raises(ValueError):
        load_identity(load_config(node_id="", data_dir=tmp_path), Role.WORKER)
    (tmp_path / "node.json").write_text(json.dumps({"node_id": "w2", "incarnation": "x"}))
    with pytest.raises(ValueError):
        load_identity(load_config(node_id="w1", data_dir=tmp_path), Role.WORKER)


def test_signal_stops_once():
    calls = []
    timer = threading.Timer(0.2, signal.raise_signal, args=(signal.SIGINT,))
    timer.start()
    run_until_signal(lambda: calls.append(1))
    assert calls == [1]


def test_hello_route(tmp_path):
    from fastapi.testclient import TestClient

    from distriml.discovery.discovery import Discovery
    from distriml.discovery.router import node_app

    me = NodeInfo("w1", Role.WORKER, "distriml", "i1", "w1:8080")
    client = TestClient(node_app(Discovery(load_config(data_dir=tmp_path), me, sources=[])))
    db = NodeInfo("db1", Role.DB, "distriml", "i1", "db1:8080")
    assert client.post("/node/hello", json=Hello(db).to_dict()).json()["responder"]["node_id"] == "w1"
    assert client.post("/node/hello", json={}).status_code == 400
    other = NodeInfo("db1", Role.DB, "otro", "i1", "db1:8080")
    assert client.post("/node/hello", json=Hello(other).to_dict()).status_code == 409