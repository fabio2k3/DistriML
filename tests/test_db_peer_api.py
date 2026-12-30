"""Aplicación HTTP de la DB (db/peer_api.py, DB-14) y su arranque (db/main.py).

Se prueba con `TestClient` sobre un `DBNode` real. Mientras el router de artefactos (WD-7) sea un stub, estas pruebas
inyectan uno mínimo de prueba. Un `RemoteDB` (el cliente de red de los workers) se conecta a la aplicación mediante un
transporte que reenvía a `TestClient`, de modo que se comprueba el contrato de /worker/* en sus dos extremos."""
import base64
import dataclasses

import pytest
from fastapi import APIRouter, Request, Response
from fastapi.testclient import TestClient

from distriml.common import catalog, constants as C, ids, routes
from distriml.common.config import Config
from distriml.common.errors import ContractError
from distriml.common.messages import Hello, NodeInfo, Role
from distriml.common.transport import TransportError
from distriml.db import main as db_main
from distriml.db.node import DBNode
from distriml.db.peer_api import create_db_app
from distriml.discovery.discovery import Discovery
from distriml.worker.remote_db import RemoteDB
from tests.conftest import SAMPLES
from tests.helpers.wal_sim import CLIENT, OTHER_CLIENT

IRIS = (SAMPLES / "iris.csv").read_bytes()
CLASSIFIER = catalog.BY_ALGORITHM["sgd_logistic"].model_def_id
SMALL = {"batch_size": 50, "epochs": 1}
H = {"X-Client-Id": CLIENT}


def test_artifact_router(store) -> APIRouter:
    """Router mínimo con las tres rutas de artefactos (lo que hará WD-7), solo para estas pruebas."""
    router = APIRouter()

    @router.put(routes.ARTIFACT)
    async def put(sha256: str, request: Request):
        return {"stored": store.put(sha256, await request.body())}

    @router.get(routes.ARTIFACT)
    def get(sha256: str):
        return Response(store.get(sha256), media_type="application/octet-stream")

    return router


test_artifact_router.__test__ = False         # no es una prueba aunque su nombre empiece por "test"


@pytest.fixture
def node(tmp_path):
    cfg = dataclasses.replace(Config(), data_dir=tmp_path, node_id="db-1")
    me = NodeInfo("db-1", Role.DB, "distriml", "inc-1", "db-1:8080")
    return DBNode(cfg, Discovery(cfg, me))


@pytest.fixture
def http(node):
    return TestClient(create_db_app(node, artifact_router=test_artifact_router), raise_server_exceptions=False)


class HttpTransport:
    """El `PeerClient` de los workers, con las peticiones reenviadas a un TestClient."""

    def __init__(self, client: TestClient):
        self.client = client

    @staticmethod
    def _check(response):
        if response.status_code == 200:
            return response
        try:
            err = response.json()["error"]
            raise ContractError(response.status_code, err["reason"], err.get("message", ""))
        except (ValueError, KeyError, TypeError):
            raise TransportError(f"status {response.status_code}") from None

    def post_json(self, address, path, body, timeout_s=None):
        return self._check(self.client.post(path, json=body)).json()

    def put_bytes(self, address, path, data, timeout_s=None):
        return self._check(self.client.put(path, content=data)).json()

    def get_bytes(self, address, path, timeout_s=None):
        return self._check(self.client.get(path)).content


@pytest.fixture
def remote(node, http):
    cfg = node.cfg
    me = NodeInfo("w-1", Role.WORKER, "distriml", "wi", "w-1:8080")
    discovery = Discovery(cfg, me)
    discovery.any_db = lambda: NodeInfo("db-1", Role.DB, "distriml", "inc-1", "db-1:8080")
    discovery.peers = lambda role=None: [NodeInfo("db-1", Role.DB, "distriml", "inc-1", "db-1:8080")]
    return RemoteDB(cfg, discovery, HttpTransport(http))


def upload(http, rid="ds", data=IRIS, headers=H):
    return http.post("/datasets", headers=headers, json={
        "client_request_id": rid, "name": "iris.csv", "sha256": ids.sha256_hex(data), "size": len(data),
        "data": base64.b64encode(data).decode()})


# ------------------------------------------------------------------------------------------ cliente
def test_the_client_api_is_mounted_on_the_node(http):
    assert http.get("/health").json() == {"status": "ok"}
    assert http.get("/model-definitions", headers=H).json() == catalog.list_definitions()
    assert http.get("/datasets").status_code == 400                  # falta X-Client-Id: el contrato del cliente sigue ahí


def test_a_client_can_upload_train_and_read_back_through_http(http, remote):
    ds = upload(http)
    assert ds.status_code == 200 and ds.json()["n_rows"] == 150
    assert upload(http).json() == ds.json()                          # idempotente
    did = ds.json()["dataset_id"]
    job = http.post("/jobs", headers=H, json={"client_request_id": "j", "dataset_id": did,
                                              "model_def_id": CLASSIFIER, "hyperparams": SMALL})
    jid = job.json()["job_id"]
    assert http.get(f"/jobs/{jid}", headers=H).json()["estado"] == C.PENDIENTE
    remote.register_worker("w1")
    asg = remote.request_job("w1")
    assert (asg.job_id, asg.total_batches) == (jid, 3)
    assert remote.get_artifact(asg.dataset_sha256) == IRIS
    assert remote.renew_lease("w1", asg.attempt_id) == C.RENEW_CONTINUE
    for k in (1, 2, 3):
        data = f"c{k}".encode()
        remote.put_artifact(ids.sha256_hex(data), data)
        assert remote.upload_checkpoint("w1", asg.attempt_id, k, ids.sha256_hex(data), {"loss": 0.1}) == C.CKPT_CONFIRMED
    model = b"modelo"
    remote.put_artifact(ids.sha256_hex(model), model)
    assert remote.complete_job("w1", asg.attempt_id, ids.sha256_hex(model), {"accuracy": 1.0}) == C.COMPLETE_OK
    done = http.get(f"/jobs/{jid}", headers=H).json()
    assert done["estado"] == C.COMPLETADO
    assert http.get(f"/jobs/{jid}/metrics", headers=H).json()["final"] == {"accuracy": 1.0}
    versions = http.get(f"/models/{done['model_id']}/versions", headers=H).json()
    assert [v["sha256"] for v in versions] == [ids.sha256_hex(model)]
    gone = http.delete(f"/models/{done['model_id']}/versions/{versions[0]['version_id']}",
                       headers=H, params={"client_request_id": "d"})
    assert gone.json()["model_deleted"] is True
    assert http.get("/models", headers=H).json() == []


def test_cancel_through_http_reaches_the_worker(http, remote):
    did = upload(http).json()["dataset_id"]
    jid = http.post("/jobs", headers=H, json={"client_request_id": "j", "dataset_id": did,
                                              "model_def_id": CLASSIFIER, "hyperparams": SMALL}).json()["job_id"]
    asg = remote.request_job("w1")
    out = http.post(f"/jobs/{jid}/cancel", headers=H, json={"client_request_id": "c"})
    assert out.json()["estado"] == C.CANCELADO
    assert remote.renew_lease("w1", asg.attempt_id) == C.RENEW_REVOKED


def test_foreign_data_is_a_404_in_the_contract_format(http):
    did = upload(http).json()["dataset_id"]
    r = http.get(f"/datasets/{did}", headers={"X-Client-Id": OTHER_CLIENT})
    assert r.status_code == 404 and r.json()["error"]["reason"] == "not_found"


def test_predict_without_an_inference_service_is_an_internal_error_not_a_crash(http):
    r = http.post("/predict", headers=H, json={"model_id": "m", "input": {"features": [1]}})
    assert r.status_code == 500 and r.json()["error"]["reason"] == "internal"


# ------------------------------------------------------------------------------------------ worker
def test_worker_routes_answer_with_the_documented_shapes(http):
    r = http.post(routes.WORKER_REGISTER, json={"worker_id": "w1"})
    assert r.status_code == 200 and r.json() == {"worker_id": "w1", "renew_interval_ms": Config().renew_interval_ms,
                                                  "lease_duration_ms": Config().lease_duration_ms}
    r = http.post(routes.WORKER_REQUEST_JOB, json={"worker_id": "w1"})
    assert r.status_code == 200 and r.json() is None
    assert http.post(routes.WORKER_RENEW, json={"worker_id": "w1", "attempt_id": "x"}).json() == {"result": C.RENEW_REVOKED}
    assert http.post(routes.WORKER_FAILURE, json={"worker_id": "w1", "attempt_id": "x", "error": "boom"}).json() == {}
    assert http.post(routes.WORKER_UNAVAILABLE, json={"worker_id": "w1", "attempt_id": "x", "sha256": "a" * 64}).json() == {}


@pytest.mark.parametrize("path,body", [
    (routes.WORKER_REGISTER, {}),
    (routes.WORKER_REQUEST_JOB, {}),
    (routes.WORKER_RENEW, {"worker_id": "w"}),
    (routes.WORKER_CHECKPOINT, {"worker_id": "w", "attempt_id": "a", "batch_idx": 1, "sha256": "s"}),
    (routes.WORKER_COMPLETE, {"worker_id": "w", "attempt_id": "a", "model_sha256": "s"}),
    (routes.WORKER_FAILURE, {"worker_id": "w", "attempt_id": "a"}),
    (routes.WORKER_UNAVAILABLE, {"worker_id": "w", "attempt_id": "a"}),
])
def test_a_worker_request_missing_a_field_is_a_400(http, path, body):
    r = http.post(path, json=body)
    assert r.status_code == 400 and r.json()["error"]["reason"] == "invalid_request"


def test_a_worker_error_travels_in_the_contract_format(http):
    r = http.post(routes.WORKER_REGISTER, json={"worker_id": ""})
    assert (r.status_code, r.json()["error"]["reason"]) == (400, "invalid_worker_id")


def test_the_worker_side_client_sees_the_same_errors(remote):
    with pytest.raises(ContractError) as err:
        remote.register_worker("")
    assert (err.value.status, err.value.reason) == (400, "invalid_worker_id")
    with pytest.raises(ContractError) as err:
        remote.get_artifact(ids.sha256_hex(b"no esta"))
    assert err.value.reason == "artifact_unavailable"


# ------------------------------------------------------------------------------------------ descubrimiento y artefactos
def test_hello_is_served_by_the_node(http, node):
    other = NodeInfo("db-2", Role.DB, "distriml", "i2", "db-2:8080")
    r = http.post(routes.NODE_HELLO, json=Hello(sender=other).to_dict())
    assert r.status_code == 200 and r.json()["responder"]["node_id"] == "db-1"
    assert http.post(routes.NODE_HELLO, json={"basura": 1}).json()["error"]["reason"] == "invalid_hello"


def test_artifacts_are_served_from_the_node_store(http, node):
    sha = ids.sha256_hex(b"hola")
    assert http.put(f"/artifacts/{sha}", content=b"hola").json() == {"stored": True}
    assert node.store.has(sha) and node.get_artifact(sha) == b"hola"
    assert http.get(f"/artifacts/{sha}").content == b"hola"


def test_the_default_artifact_router_is_still_the_wd7_stub(node):
    with pytest.raises(NotImplementedError):
        create_db_app(node)


# ------------------------------------------------------------------------------------------ main
def test_main_wires_everything_in_order_and_stops_orderly(tmp_path, monkeypatch):
    import threading
    calls, stopped = [], threading.Event()      # `stopped` nunca se activa: si serve retornara, main terminaría el proceso
    monkeypatch.setenv("DISTRIML_NODE_ID", "db-9")
    monkeypatch.setenv("DISTRIML_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DISTRIML_ADVERTISE", "db-9:8080")
    monkeypatch.setattr(db_main, "create_db_app", lambda n: calls.append(("app", type(n).__name__)) or "APP")
    monkeypatch.setattr(db_main, "serve", lambda app, cfg: (calls.append(("serve", app, cfg.node_id)), stopped.wait()))
    monkeypatch.setattr(db_main.Discovery, "start", lambda self: calls.append(("discovery.start",)))
    monkeypatch.setattr(db_main.Discovery, "stop", lambda self: calls.append(("discovery.stop",)))
    monkeypatch.setattr(db_main.DBNode, "start", lambda self: calls.append(("node.start",)))
    monkeypatch.setattr(db_main.DBNode, "stop", lambda self: calls.append(("node.stop",)))

    def fake_run(on_stop):
        import time
        time.sleep(0.2)                              # deja arrancar el hilo del servidor
        calls.append(("signal",))
        on_stop()

    monkeypatch.setattr(db_main, "run_until_signal", fake_run)
    db_main.main()
    names = [c[0] for c in calls]
    assert names.index("app") < names.index("discovery.start") < names.index("node.start") < names.index("signal")
    assert names[names.index("signal"):] == ["signal", "node.stop", "discovery.stop"]
    assert ("serve", "APP", "db-9") in calls
    identity = (tmp_path / "node.json").read_text()
    assert "db-9" in identity


def test_main_starts_a_db_node_and_exits_the_process_if_the_server_dies(tmp_path, monkeypatch):
    import threading
    monkeypatch.setenv("DISTRIML_NODE_ID", "db-9")
    monkeypatch.setenv("DISTRIML_DATA_DIR", str(tmp_path))
    seen, exits, done = {}, [], threading.Event()
    monkeypatch.setattr(db_main, "create_db_app", lambda n: seen.setdefault("role", n.discovery.me.role) and "APP")
    monkeypatch.setattr(db_main, "serve", lambda app, cfg: (_ for _ in ()).throw(RuntimeError("caído")))
    monkeypatch.setattr(db_main.os, "_exit", lambda code: (exits.append(code), done.set()))
    monkeypatch.setattr(db_main.Discovery, "start", lambda self: None)
    monkeypatch.setattr(db_main.Discovery, "stop", lambda self: None)
    monkeypatch.setattr(db_main, "run_until_signal", lambda on_stop: (done.wait(5), on_stop()))
    db_main.main()
    assert seen["role"] == Role.DB
    assert exits == [1]


def test_main_without_a_node_id_refuses_to_start(tmp_path, monkeypatch):
    monkeypatch.delenv("DISTRIML_NODE_ID", raising=False)
    monkeypatch.setenv("DISTRIML_DATA_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="DISTRIML_NODE_ID"):
        db_main.main()


def test_main_keeps_the_incarnation_across_restarts(tmp_path):
    from distriml.common.bootstrap import load_identity
    cfg = dataclasses.replace(Config(), data_dir=tmp_path, node_id="db-9")
    first = load_identity(cfg, Role.DB)
    assert load_identity(cfg, Role.DB).incarnation == first.incarnation


# ----------------------------------------------------------------------------------------------- /peer/* (DB-4)
def _digest(node_id="db-9", root="0" * 64):
    return {"node_id": node_id, "incarnation": "i9", "term": 0, "root_hash": root, "ca_address": None,
            "stats_delta": {}}


def test_peer_digest_summary_pushpull_over_http(node, http):
    r = http.post("/peer/digest", json=_digest()).json()
    assert r["result"] == "ack" and r["node_id"] == node.node_id
    assert http.post("/peer/digest", json=_digest(root="f" * 64)).json()["result"] == "need"
    assert http.post("/peer/summary", json={"watermark": {}, "gaps": {}}).json() == node.entries.summary()
    out = http.post("/peer/pushpull", json={"entries": [], "summary": {"watermark": {}, "gaps": {}}}).json()
    assert out["more"] is False and out["entries"] == []


def test_peer_routes_reject_bad_bodies(http):
    assert http.post("/peer/digest", json={"node_id": "x"}).status_code == 400
    assert http.post("/peer/pushpull", json={"entries": 3}).status_code == 400


def test_node_entry_set_tracks_own_writes_and_peer_ingest(node, http):
    from tests.helpers.wal_sim import SimNode, dataset
    from distriml.db import wal as W
    e = SimNode("db-9").create(W.DATASET_CREATED, dataset("ds-peer", sha="c" * 64))
    before = node.entries.root_hash()
    http.post("/peer/pushpull", json={"entries": [e.to_dict()], "summary": None})
    assert e.entry_id in node.entries and node.entries.root_hash() != before
    out = http.post("/peer/pushpull", json={"entries": [], "summary": {"watermark": {}, "gaps": {}}}).json()
    assert [x["entry_id"] for x in out["entries"]] == [list(e.entry_id)] or len(out["entries"]) == 1
