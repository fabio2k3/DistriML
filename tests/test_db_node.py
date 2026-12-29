"""Nodo DB (db/node.py, DB-13) con la pila real: WAL en disco, estado derivado, escritura, asignación y almacén de
artefactos. Solo los relojes son falsos. Prueba que `DBNode` cumple `DBService` de cliente y de worker y que el
Hito 1 se sostiene de punta a punta: un job se entrena por completo, cancelar revoca al worker y reiniciar el nodo lo
recupera todo del WAL."""
import dataclasses

import pytest

from distriml.common import catalog, constants as C, ids
from distriml.common.config import Config
from distriml.common.errors import ContractError
from distriml.common.messages import NodeInfo, Role
from distriml.db import wal as W
from distriml.db.node import DBNode, entry_text, page
from distriml.db.wal import WALStore
from distriml.discovery.discovery import Discovery
from tests.conftest import SAMPLES
from tests.helpers.wal_sim import CLIENT, OTHER_CLIENT

IRIS = (SAMPLES / "iris.csv").read_bytes()
IRIS_NAMES = (SAMPLES / "iris_names.csv").read_bytes()
DIABETES = (SAMPLES / "diabetes.csv").read_bytes()
CLASSIFIER = catalog.BY_ALGORITHM["sgd_logistic"].model_def_id
SMALL = {"batch_size": 50, "epochs": 1}                  # iris: 3 batches


class Rig:
    """Un nodo DB con reloj falso; `boot()` lo reinicia desde el disco."""

    def __init__(self, tmp_path, **cfg):
        self.tmp = tmp_path
        self.cfg = dataclasses.replace(Config(), data_dir=tmp_path, node_id="db-1", **cfg)
        self.clock = [0]
        self.node = None
        self.boot()

    def boot(self):
        if self.node is not None:
            self.node.stop()
        me = NodeInfo("db-1", Role.DB, "distriml", "inc-1", "db-1:8080")
        self.node = DBNode(self.cfg, Discovery(self.cfg, me), clock=lambda: self.clock[0],
                           now_ms=lambda: 5_000 + self.clock[0])
        self.node.start()

    def dataset(self, rid="ds", data=IRIS, client=CLIENT, name="iris.csv"):
        return self.node.create_dataset(client, rid, name, ids.sha256_hex(data), len(data), data)

    def job(self, rid="job", ds=None, client=CLIENT, hp=None):
        ds = ds or self.dataset(f"ds-{rid}", client=client)["dataset_id"]
        return self.node.create_job(client, rid, ds, CLASSIFIER, SMALL if hp is None else hp)

    def put(self, data: bytes) -> str:
        sha = ids.sha256_hex(data)
        self.node.put_artifact(sha, data)
        return sha

    def train(self, worker, asg, upto=None):
        for k in range(asg.next_batch, (upto or asg.total_batches) + 1):
            sha = self.put(f"ckpt-{asg.attempt_id}-{k}".encode())
            assert self.node.upload_checkpoint(worker, asg.attempt_id, k, sha, {"loss": 1.0 / k}) == C.CKPT_CONFIRMED

    def finish(self, worker, asg):
        sha = self.put(f"model-{asg.attempt_id}".encode())
        return self.node.complete_job(worker, asg.attempt_id, sha, {"accuracy": 0.9}), sha

    def run_to_completion(self, rid="job", worker="w1", **kw):
        jid = self.job(rid, **kw)["job_id"]
        asg = self.node.request_job(worker)
        self.train(worker, asg)
        assert self.finish(worker, asg)[0] == C.COMPLETE_OK
        return jid, asg

    def ops(self):
        return [e.op for e in WALStore(self.tmp / "wal.csv").load()]


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def err(call, *args, **kw) -> tuple[int, str]:
    with pytest.raises(ContractError) as info:
        call(*args, **kw)
    return info.value.status, info.value.reason


# ------------------------------------------------------------------------------------------ utilidades
def test_ping_and_catalog(rig):
    assert rig.node.ping() == {"status": "ok"}
    assert rig.node.list_model_definitions() == catalog.list_definitions()


def test_entry_text_is_leader_incarnation_counter():
    assert entry_text(("db-1", "i1", 7)) == "db-1:i1:7"
    assert entry_text(["db-1", "i1", 7]) == "db-1:i1:7"


def test_page_returns_the_rows_after_the_cursor():
    rows = [{"k": str(i)} for i in range(5)]
    assert page(rows, "k", 2, None) == rows[:2]
    assert page(rows, "k", 2, "1") == rows[2:4]
    assert page(rows, "k", 10, "3") == rows[4:]
    assert page(rows, "k", 2, "zzz") == []
    for bad in (0, -1, True, "3", None):
        assert err(page, rows, "k", bad, None) == (400, "invalid_limit")


# ------------------------------------------------------------------------------------------ datasets
def test_create_dataset_writes_one_entry_and_stores_the_artifact(rig):
    out = rig.dataset()
    assert out["dataset_id"] == ids.derive_dataset_id(CLIENT, "ds")
    assert (out["n_rows"], out["n_features"]) == (150, 4)
    assert out["classes"] == [0, 1, 2]
    assert "class_names" not in out and "already_existed" not in out
    assert rig.node.store.has(ids.sha256_hex(IRIS))
    assert rig.ops() == [W.DATASET_CREATED]
    assert out["entry_id"] == entry_text(next(iter(WALStore(rig.tmp / "wal.csv").load())).entry_id)


def test_create_dataset_with_text_labels_returns_the_class_names(rig):
    out = rig.dataset(data=IRIS_NAMES)
    assert out["class_names"] and len(out["class_names"]) == len(out["classes"])
    assert rig.dataset("again", data=IRIS_NAMES)["class_names"] == out["class_names"]


def test_create_dataset_is_idempotent(rig):
    first = rig.dataset()
    assert rig.dataset() == first
    assert rig.ops() == [W.DATASET_CREATED]


def test_same_request_id_with_other_content_is_a_409(rig):
    rig.dataset()
    assert err(rig.dataset, "ds", DIABETES) == (409, "request_id_reused")
    assert rig.ops() == [W.DATASET_CREATED]


def test_same_content_under_another_request_id_is_not_stored_twice(rig):
    first = rig.dataset("a")
    second = rig.dataset("b", name="otro.csv")
    assert second["dataset_id"] == first["dataset_id"] and second["entry_id"] == first["entry_id"]
    assert second["already_existed"] is True
    assert rig.ops() == [W.DATASET_CREATED]
    assert rig.dataset("b", name="otro.csv") == second          # y el reintento sigue igual


def test_the_same_content_from_two_clients_is_independent(rig):
    a, b = rig.dataset("x"), rig.dataset("x", client=OTHER_CLIENT)
    assert a["dataset_id"] != b["dataset_id"] and "already_existed" not in b
    assert [d["dataset_id"] for d in rig.node.list_datasets(CLIENT)] == [a["dataset_id"]]


def test_hash_or_size_mismatch_is_a_400_and_writes_nothing(rig):
    n = rig.node
    assert err(n.create_dataset, CLIENT, "r", "n", ids.sha256_hex(b"otro"), len(IRIS), IRIS) == (400, "hash_mismatch")
    assert err(n.create_dataset, CLIENT, "r", "n", ids.sha256_hex(IRIS), len(IRIS) + 1, IRIS) == (400, "hash_mismatch")
    assert rig.ops() == [] and not n.store.has(ids.sha256_hex(IRIS))


def test_an_invalid_csv_is_a_400_and_stores_nothing(rig):
    bad = b"a,b\nno,csv,valido\n"
    assert err(rig.node.create_dataset, CLIENT, "r", "n", ids.sha256_hex(bad), len(bad), bad)[0] == 400
    assert rig.ops() == [] and not rig.node.store.has(ids.sha256_hex(bad))


def test_a_dataset_over_the_size_limit_is_rejected(tmp_path):
    small = Rig(tmp_path, max_dataset_bytes=100)
    assert err(small.dataset)[0] == 400
    assert small.ops() == [] and not small.node.store.has(ids.sha256_hex(IRIS))


def test_list_and_get_datasets(tmp_path):
    rig = Rig(tmp_path)
    ids_ = [rig.dataset(f"d{i}", data=IRIS + b"\n" * i)["dataset_id"] for i in range(3)]
    assert [d["dataset_id"] for d in rig.node.list_datasets(CLIENT)] == ids_
    assert [d["dataset_id"] for d in rig.node.list_datasets(CLIENT, limit=2)] == ids_[:2]
    assert [d["dataset_id"] for d in rig.node.list_datasets(CLIENT, limit=2, cursor=ids_[1])] == ids_[2:]
    assert rig.node.list_datasets(OTHER_CLIENT) == []
    got = rig.node.get_dataset(CLIENT, ids_[0])
    assert got == {"dataset_id": ids_[0], "name": "iris.csv", "sha256": ids.sha256_hex(IRIS), "size": len(IRIS),
                   "replicas": 1}


def test_get_dataset_hides_foreign_and_unknown_ones_the_same_way(rig):
    did = rig.dataset()["dataset_id"]
    assert err(rig.node.get_dataset, OTHER_CLIENT, did) == (404, "not_found")
    assert err(rig.node.get_dataset, CLIENT, "nope") == (404, "not_found")
    assert err(rig.node.get_dataset, CLIENT, 5) == (404, "not_found")


def test_get_dataset_reports_zero_replicas_if_the_artifact_is_missing(rig):
    did = rig.dataset()["dataset_id"]
    rig.node.store.delete(ids.sha256_hex(IRIS))
    assert rig.node.get_dataset(CLIENT, did)["replicas"] == 0


# ------------------------------------------------------------------------------------------ jobs
def test_create_job_merges_hyperparams_and_computes_batches(rig):
    out = rig.job()
    assert out["job_id"] == ids.derive_job_id(CLIENT, "job")
    job = rig.node.get_job(CLIENT, out["job_id"])
    assert job["estado"] == C.PENDIENTE and job["total_batches"] == 3
    assert job["hyperparams"]["batch_size"] == 50 and "seed" in job["hyperparams"]
    assert rig.ops() == [W.DATASET_CREATED, W.JOB_CREATED]


def test_create_job_is_idempotent(rig):
    first = rig.job()
    assert rig.job(ds=rig.dataset("ds-job")["dataset_id"]) == first
    assert rig.ops().count(W.JOB_CREATED) == 1


def test_a_retry_returns_the_job_even_if_the_dataset_is_gone_from_the_store(rig):
    first = rig.job()
    ds = rig.node.state.datasets(CLIENT)[0]["dataset_id"]
    rig.node.store.delete(ids.sha256_hex(IRIS))
    assert rig.job(ds=ds) == first


def test_same_request_id_with_other_parameters_is_a_409(rig):
    out = rig.job()
    ds = rig.node.state.datasets(CLIENT)[0]["dataset_id"]
    assert err(rig.node.create_job, CLIENT, "job", ds, CLASSIFIER, {"batch_size": 25, "epochs": 1}) == (409, "request_id_reused")
    assert err(rig.node.create_job, CLIENT, "job", ds, catalog.BY_ALGORITHM["perceptron"].model_def_id,
               SMALL) == (409, "request_id_reused")
    assert out["job_id"] and rig.ops().count(W.JOB_CREATED) == 1


KNN_A = "f2819ed5-6888-5083-9eef-bc0e57c582b9"          # knn_classifier
KNN_B = "ef5f0956-311b-5c63-9762-44baf5f479b9"          # otro modelo con los mismos hiperparámetros por defecto


def test_same_request_id_with_another_dataset_or_model_is_a_409(rig):
    n = rig.node
    d1 = rig.dataset("d1")["dataset_id"]
    d2 = rig.dataset("d2", data=IRIS + b"\n")["dataset_id"]
    assert n.create_job(CLIENT, "j", d1, KNN_A, None)["job_id"]
    assert err(n.create_job, CLIENT, "j", d2, KNN_A, None) == (409, "request_id_reused")
    assert err(n.create_job, CLIENT, "j", d1, KNN_B, None) == (409, "request_id_reused")
    assert err(n.create_job, CLIENT, "j", d1, KNN_A, {"k": 3}) == (409, "request_id_reused")
    assert rig.ops().count(W.JOB_CREATED) == 1


def test_non_text_ids_are_a_clean_error_not_a_crash(rig):
    n = rig.node
    assert err(n.get_dataset, CLIENT, ["x"]) == (404, "not_found")
    assert err(n.create_job, CLIENT, "j", ["x"], CLASSIFIER, SMALL) == (400, "dataset_not_found")
    assert err(n.get_job, CLIENT, ["x"]) == (404, "not_found")
    assert err(n.list_model_versions, CLIENT, ["x"]) == (404, "not_found")


def test_a_payload_the_state_would_reject_is_a_400_and_writes_nothing(rig):
    assert err(rig.node.create_dataset, CLIENT, "r", 123, ids.sha256_hex(IRIS), len(IRIS), IRIS) == (400, "invalid_request")
    assert rig.ops() == []


def test_create_job_validates_the_request(rig):
    ds = rig.dataset()["dataset_id"]
    n = rig.node
    assert err(n.create_job, CLIENT, "j", ds, "no-existe", SMALL)[0] == 400
    assert err(n.create_job, CLIENT, "j", ds, CLASSIFIER, ["no", "objeto"]) == (400, "invalid_hyperparams")
    assert err(n.create_job, CLIENT, "j", ds, CLASSIFIER, {"epochs": -3})[0] == 400
    assert err(n.create_job, CLIENT, "j", "no-existe", CLASSIFIER, SMALL) == (400, "dataset_not_found")
    assert err(n.create_job, CLIENT, "j", 7, CLASSIFIER, SMALL) == (400, "dataset_not_found")
    assert err(n.create_job, OTHER_CLIENT, "j", ds, CLASSIFIER, SMALL) == (400, "dataset_not_found")
    assert rig.ops() == [W.DATASET_CREATED]


def test_create_job_refuses_a_dataset_that_does_not_fit_the_model(rig):
    ds = rig.dataset("d", data=DIABETES)["dataset_id"]            # etiquetas continuas: solo regresión
    assert err(rig.node.create_job, CLIENT, "j", ds, CLASSIFIER, SMALL)[0] == 400
    assert W.JOB_CREATED not in rig.ops()


def test_create_job_with_a_missing_dataset_artifact_is_a_503(rig):
    ds = rig.dataset()["dataset_id"]
    rig.node.store.delete(ids.sha256_hex(IRIS))
    assert err(rig.node.create_job, CLIENT, "j", ds, CLASSIFIER, SMALL) == (503, "dataset_unavailable")
    assert W.JOB_CREATED not in rig.ops()


def test_get_and_list_jobs(rig):
    a = rig.job("a")["job_id"]
    b = rig.job("b")["job_id"]
    assert [j["job_id"] for j in rig.node.list_jobs(CLIENT)] == [a, b]
    assert [j["job_id"] for j in rig.node.list_jobs(CLIENT, limit=1)] == [a]
    assert [j["job_id"] for j in rig.node.list_jobs(CLIENT, limit=5, cursor=a)] == [b]
    assert rig.node.list_jobs(CLIENT, estado=C.COMPLETADO) == []
    assert len(rig.node.list_jobs(CLIENT, estado=C.PENDIENTE)) == 2
    assert rig.node.list_jobs(OTHER_CLIENT) == []
    assert err(rig.node.get_job, OTHER_CLIENT, a) == (404, "not_found")
    assert err(rig.node.get_job, CLIENT, "nope") == (404, "not_found")
    assert err(rig.node.get_job, CLIENT, None) == (404, "not_found")


def expire(rig):
    rig.clock[0] += rig.cfg.lease_duration_ms + rig.cfg.epsilon_ms + 1


@pytest.mark.parametrize("read", [
    lambda n, jid: n.get_job(CLIENT, jid),
    lambda n, jid: n.list_jobs(CLIENT),
    lambda n, jid: n.get_job_metrics(CLIENT, jid),
], ids=["get_job", "list_jobs", "get_job_metrics"])
def test_reads_notice_an_expired_lease(rig, read):
    jid = rig.job()["job_id"]
    rig.node.request_job("w1")
    assert rig.node.get_job(CLIENT, jid)["estado"] == C.EN_EJECUCION
    expire(rig)
    read(rig.node, jid)
    assert rig.ops()[-1] == W.ATTEMPT_REVOKED
    assert rig.node.state.job(jid)["estado"] == C.PENDIENTE


# ------------------------------------------------------------------------------------------ de punta a punta
def test_a_job_trains_to_completion_through_the_node(rig):
    n = rig.node
    cfg = n.register_worker("w1")
    assert (cfg.worker_id, cfg.lease_duration_ms) == ("w1", rig.cfg.lease_duration_ms)
    assert n.request_job("w1") is None
    jid = rig.job()["job_id"]
    asg = n.request_job("w1")
    assert (asg.job_id, asg.next_batch, asg.total_batches) == (jid, 1, 3)
    assert n.get_job(CLIENT, jid)["estado"] == C.EN_EJECUCION
    assert n.get_artifact(asg.dataset_sha256) == IRIS
    assert n.renew_lease("w1", asg.attempt_id) == C.RENEW_CONTINUE
    rig.train("w1", asg, 2)
    assert n.get_job(CLIENT, jid)["last_confirmed_batch"] == 2
    rig.train("w1", asg)
    result, sha = rig.finish("w1", asg)
    assert result == C.COMPLETE_OK
    job = n.get_job(CLIENT, jid)
    assert job["estado"] == C.COMPLETADO and job["model_id"] == ids.derive_model_id(jid)
    metrics = n.get_job_metrics(CLIENT, jid)
    assert [b["batch_idx"] for b in metrics["batches"]] == [1, 2, 3]
    assert metrics["batches"][1]["metrics"] == {"loss": 0.5}
    assert metrics["final"] == {"accuracy": 0.9} and metrics["estado"] == C.COMPLETADO and metrics["job_id"] == jid
    models = n.list_models(CLIENT)
    assert [m["model_id"] for m in models] == [job["model_id"]] and models[0]["versions"] == 1
    versions = n.list_model_versions(CLIENT, job["model_id"])
    assert [(v["sha256"], v["canonical"]) for v in versions] == [(sha, True)]
    assert n.get_model_version(CLIENT, job["model_id"], versions[0]["version_id"]) == versions[0]


def test_worker_failure_and_unavailable_reports_revoke_the_attempt(rig):
    jid = rig.job()["job_id"]
    first = rig.node.request_job("w1")
    rig.node.report_failure("w1", first.attempt_id, "boom")
    job = rig.node.state.job(jid)
    assert (job["estado"], job["attempts_count"]) == (C.PENDIENTE, 1)
    rig.clock[0] += 10 * rig.cfg.t_sync_ms
    second = rig.node.request_job("w1")
    rig.node.report_unavailable("w1", second.attempt_id, "a" * 64)
    job = rig.node.state.job(jid)
    assert (job["estado"], job["unstarted_count"]) == (C.PENDIENTE, 1)
    assert [a["revoke_reason"] for a in job["attempts"]] == [C.WORKER_ERROR, C.ARTIFACT_UNAVAILABLE]


def test_metrics_of_a_running_job_have_no_final_result(rig):
    jid = rig.job()["job_id"]
    asg = rig.node.request_job("w1")
    rig.train("w1", asg, 1)
    out = rig.node.get_job_metrics(CLIENT, jid)
    assert out["final"] is None and out["estado"] == C.EN_EJECUCION and len(out["batches"]) == 1


def test_metrics_and_versions_are_private(rig):
    jid, _ = rig.run_to_completion()
    mid = ids.derive_model_id(jid)
    vid = rig.node.list_model_versions(CLIENT, mid)[0]["version_id"]
    n = rig.node
    assert err(n.get_job_metrics, OTHER_CLIENT, jid) == (404, "not_found")
    assert err(n.get_job_metrics, CLIENT, "nope") == (404, "not_found")
    assert err(n.list_model_versions, OTHER_CLIENT, mid) == (404, "not_found")
    assert err(n.list_model_versions, CLIENT, "nope") == (404, "not_found")
    assert err(n.get_model_version, OTHER_CLIENT, mid, vid) == (404, "not_found")
    assert err(n.get_model_version, CLIENT, mid, "nope") == (404, "not_found")
    assert n.list_models(OTHER_CLIENT) == []


def test_list_models_pages(rig):
    made = [rig.run_to_completion(f"j{i}", hp={"batch_size": 50, "epochs": 1, "seed": i})[0] for i in range(3)]
    models = [m["model_id"] for m in rig.node.list_models(CLIENT)]
    assert models == [ids.derive_model_id(j) for j in made]
    assert [m["model_id"] for m in rig.node.list_models(CLIENT, limit=2)] == models[:2]
    assert [m["model_id"] for m in rig.node.list_models(CLIENT, limit=2, cursor=models[1])] == models[2:]


# ------------------------------------------------------------------------------------------ cancelar
def test_cancel_a_pending_job(rig):
    jid = rig.job()["job_id"]
    out = rig.node.cancel_job(CLIENT, "c1", jid)
    assert out["estado"] == C.CANCELADO and out["entry_id"]
    assert rig.node.get_job(CLIENT, jid)["estado"] == C.CANCELADO
    assert rig.ops() == [W.DATASET_CREATED, W.JOB_CREATED, W.JOB_CANCELLED]
    assert rig.node.request_job("w1") is None


def test_cancel_a_running_job_revokes_its_attempt_and_the_worker_finds_out(rig):
    jid = rig.job()["job_id"]
    asg = rig.node.request_job("w1")
    rig.train("w1", asg, 1)
    out = rig.node.cancel_job(CLIENT, "c1", jid)
    assert out["estado"] == C.CANCELADO
    job = rig.node.get_job(CLIENT, jid)
    assert job["estado"] == C.CANCELADO and job["attempt_vigente"] is None
    assert [(a["estado"], a["revoke_reason"]) for a in job["attempts"]] == [(C.ATTEMPT_REVOCADO, C.CANCEL)]
    assert rig.node.renew_lease("w1", asg.attempt_id) == C.RENEW_REVOKED
    sha = rig.put(b"late")
    assert rig.node.upload_checkpoint("w1", asg.attempt_id, 2, sha, {}) != C.CKPT_CONFIRMED
    assert rig.ops()[-2:] == [W.ATTEMPT_REVOKED, W.JOB_CANCELLED]
    assert job["attempts_count"] == job["lost_count"] == job["unstarted_count"] == 0       # CANCEL no gasta presupuesto


def test_cancel_is_idempotent_and_does_not_write_twice(rig):
    jid = rig.job()["job_id"]
    rig.node.request_job("w1")
    first = rig.node.cancel_job(CLIENT, "c1", jid)
    count = len(rig.ops())
    assert rig.node.cancel_job(CLIENT, "c1", jid) == first
    assert len(rig.ops()) == count


def test_a_cancel_retry_still_works_after_a_restart(rig):
    jid = rig.job()["job_id"]
    first = rig.node.cancel_job(CLIENT, "c1", jid)
    rig.boot()
    assert rig.node.cancel_job(CLIENT, "c1", jid) == first


def test_cancel_request_id_reused_for_another_job_is_a_409(rig):
    a = rig.job("a")["job_id"]
    b = rig.job("b")["job_id"]
    rig.node.cancel_job(CLIENT, "c1", a)
    assert err(rig.node.cancel_job, CLIENT, "c1", b) == (409, "request_id_reused")
    assert rig.node.get_job(CLIENT, b)["estado"] == C.PENDIENTE


def test_cancelling_a_finished_job_is_a_409_and_changes_nothing(rig):
    jid, _ = rig.run_to_completion()
    count = len(rig.ops())
    assert err(rig.node.cancel_job, CLIENT, "c1", jid) == (409, "job_terminal")
    assert len(rig.ops()) == count and rig.node.get_job(CLIENT, jid)["estado"] == C.COMPLETADO


def test_cancelling_an_already_cancelled_job_with_a_new_request_id_is_a_409(rig):
    jid = rig.job()["job_id"]
    rig.node.cancel_job(CLIENT, "c1", jid)
    assert err(rig.node.cancel_job, CLIENT, "c2", jid) == (409, "job_terminal")


def test_cancelling_a_foreign_or_unknown_job_is_a_404(rig):
    jid = rig.job()["job_id"]
    assert err(rig.node.cancel_job, OTHER_CLIENT, "c", jid) == (404, "not_found")
    assert err(rig.node.cancel_job, CLIENT, "c", "nope") == (404, "not_found")
    assert rig.ops()[-1] == W.JOB_CREATED


def test_cancel_sees_a_job_that_the_expired_lease_already_failed(tmp_path):
    rig = Rig(tmp_path, max_unstarted=1)
    jid = rig.job()["job_id"]
    rig.node.request_job("w1")
    expire(rig)                                  # nunca arrancó: agota el presupuesto y el job pasa a FALLIDO
    assert err(rig.node.cancel_job, CLIENT, "c1", jid) == (409, "job_terminal")
    assert rig.node.get_job(CLIENT, jid)["estado"] == C.FALLIDO
    assert W.JOB_CANCELLED not in rig.ops()


def test_cancel_forgets_the_attempt_and_any_reassignment_delay(rig):
    jid = rig.job()["job_id"]
    asg = rig.node.request_job("w1")
    rig.node.renew_lease("w1", asg.attempt_id)
    assert asg.attempt_id in rig.node.assigner._last_renew_ms
    rig.node.cancel_job(CLIENT, "c1", jid)
    assert asg.attempt_id not in rig.node.assigner._last_renew_ms
    assert asg.attempt_id not in rig.node.assigner._started


def test_cancel_drops_the_reassignment_delay_of_a_job_that_lost_its_worker(rig):
    jid = rig.job()["job_id"]
    rig.node.request_job("w1")
    rig.node.renew_lease("w1", rig.node.state.job(jid)["attempt_vigente"])
    expire(rig)
    rig.node.get_job(CLIENT, jid)                                         # se detecta la pérdida: hay retardo
    assert jid in rig.node.assigner._not_before_ms
    rig.node.cancel_job(CLIENT, "c1", jid)
    assert jid not in rig.node.assigner._not_before_ms


def test_cancel_notices_an_expired_lease_first(rig):
    jid = rig.job()["job_id"]
    rig.node.request_job("w1")
    rig.clock[0] = rig.cfg.lease_duration_ms + rig.cfg.epsilon_ms + 1
    rig.node.cancel_job(CLIENT, "c1", jid)
    job = rig.node.get_job(CLIENT, jid)
    assert [a["revoke_reason"] for a in job["attempts"]] == [C.NEVER_STARTED]
    assert job["estado"] == C.CANCELADO


# ------------------------------------------------------------------------------------------ borrar versiones
def test_delete_the_only_version_removes_the_model(rig):
    jid, _ = rig.run_to_completion()
    mid = ids.derive_model_id(jid)
    vid = rig.node.list_model_versions(CLIENT, mid)[0]["version_id"]
    out = rig.node.delete_model_version(CLIENT, "d1", mid, vid)
    assert (out["deleted"], out["model_deleted"], out["canonical_version_id"]) == (vid, True, None) and out["entry_id"]
    assert rig.node.list_models(CLIENT) == []
    assert err(rig.node.list_model_versions, CLIENT, mid) == (404, "not_found")
    assert rig.node.get_job_metrics(CLIENT, jid)["final"] is None          # el modelo ya no existe
    assert rig.ops()[-1] == W.MODEL_VERSION_DELETED


def test_delete_is_idempotent_even_though_the_model_is_gone(rig):
    jid, _ = rig.run_to_completion()
    mid = ids.derive_model_id(jid)
    vid = rig.node.list_model_versions(CLIENT, mid)[0]["version_id"]
    first = rig.node.delete_model_version(CLIENT, "d1", mid, vid)
    count = len(rig.ops())
    assert rig.node.delete_model_version(CLIENT, "d1", mid, vid) == first
    assert len(rig.ops()) == count
    rig.boot()
    assert rig.node.delete_model_version(CLIENT, "d1", mid, vid) == first


def test_delete_request_id_reused_for_another_version_is_a_409(rig):
    jid, _ = rig.run_to_completion()
    mid = ids.derive_model_id(jid)
    vid = rig.node.list_model_versions(CLIENT, mid)[0]["version_id"]
    rig.node.delete_model_version(CLIENT, "d1", mid, vid)
    assert err(rig.node.delete_model_version, CLIENT, "d1", mid, "otra") == (409, "request_id_reused")


def test_delete_hides_foreign_and_unknown_things_with_a_404_and_writes_nothing(rig):
    jid, _ = rig.run_to_completion()
    mid = ids.derive_model_id(jid)
    vid = rig.node.list_model_versions(CLIENT, mid)[0]["version_id"]
    count = len(rig.ops())
    n = rig.node
    assert err(n.delete_model_version, OTHER_CLIENT, "d", mid, vid) == (404, "not_found")
    assert err(n.delete_model_version, CLIENT, "d", "nope", vid) == (404, "not_found")
    assert err(n.delete_model_version, CLIENT, "d", mid, "nope") == (404, "not_found")
    assert len(rig.ops()) == count and len(n.list_model_versions(CLIENT, mid)) == 1


def two_versions(rig):
    """Un job completado por dos attempts distintos (lo que dejaría un reparto de red): dos versiones del modelo."""
    jid, first = rig.run_to_completion()
    w = rig.node.write
    w.as_ca(W.JOB_ASSIGNED, {"job_id": jid, "attempt_id": "att-2", "worker_id": "w2", "lease_duration_ms": 10_000,
                             "base": None})
    for k in (1, 2, 3):
        w.as_ca(W.BATCH_CONFIRMED, {"job_id": jid, "attempt_id": "att-2", "batch_idx": k,
                                    "checkpoint_sha256": ids.sha256_hex(f"c2-{k}".encode()), "metrics": {"loss": 0.0}})
    w.as_ca(W.JOB_COMPLETED, {"job_id": jid, "attempt_id": "att-2", "model_sha256": ids.sha256_hex(b"m2"),
                              "metrics": {"accuracy": 0.5}})
    return jid, ids.derive_model_id(jid), first.attempt_id


def test_delete_one_of_two_versions_keeps_the_model_and_promotes_the_other(rig):
    jid, mid, _ = two_versions(rig)
    versions = rig.node.list_model_versions(CLIENT, mid)
    assert len(versions) == 2 and [v["canonical"] for v in versions].count(True) == 1
    canonical = next(v for v in versions if v["canonical"])["version_id"]
    other = next(v for v in versions if not v["canonical"])["version_id"]
    out = rig.node.delete_model_version(CLIENT, "d1", mid, canonical)
    assert (out["deleted"], out["model_deleted"], out["canonical_version_id"]) == (canonical, False, other)
    assert [v["version_id"] for v in rig.node.list_model_versions(CLIENT, mid)] == [other]
    assert rig.node.list_models(CLIENT)[0]["versions"] == 1
    assert rig.node.get_job_metrics(CLIENT, jid)["final"] is not None
    assert rig.node.delete_model_version(CLIENT, "d1", mid, canonical) == out          # el reintento no cambia


def test_delete_a_non_canonical_version_keeps_the_canonical_one(rig):
    _, mid, _ = two_versions(rig)
    versions = rig.node.list_model_versions(CLIENT, mid)
    canonical = next(v for v in versions if v["canonical"])["version_id"]
    other = next(v for v in versions if not v["canonical"])["version_id"]
    out = rig.node.delete_model_version(CLIENT, "d1", mid, other)
    assert (out["model_deleted"], out["canonical_version_id"]) == (False, canonical)


# ------------------------------------------------------------------------------------------ inferencia (WD-10)
def test_predict_and_stats_need_the_inference_service(rig):
    with pytest.raises(NotImplementedError):
        rig.node.predict(CLIENT, "m", {"features": [1]})
    with pytest.raises(NotImplementedError):
        rig.node.get_model_stats(CLIENT, "m")


def test_predict_and_stats_are_delegated_with_every_argument(tmp_path):
    calls = []

    class Fake:
        def predict(self, *a):
            calls.append(("predict", a))
            return {"prediction": 1}

        def model_stats(self, *a):
            calls.append(("stats", a))
            return {"total_calls": 0}

    me = NodeInfo("db-1", Role.DB, "distriml", "inc-1", "db-1:8080")
    cfg = dataclasses.replace(Config(), data_dir=tmp_path, node_id="db-1")
    node = DBNode(cfg, Discovery(cfg, me), inference=Fake())
    assert node.predict(CLIENT, "m", {"features": [1]}, "v", 2) == {"prediction": 1}
    assert node.get_model_stats(CLIENT, "m", "v", 10, 20) == {"total_calls": 0}
    assert calls == [("predict", (CLIENT, "m", {"features": [1]}, "v", 2)), ("stats", (CLIENT, "m", "v", 10, 20))]


# ------------------------------------------------------------------------------------------ artefactos
def test_put_and_get_artifact(rig):
    sha = rig.put(b"datos")
    assert rig.node.get_artifact(sha) == b"datos"
    rig.node.put_artifact(sha, b"datos")                                    # repetir es inofensivo
    assert err(rig.node.put_artifact, sha, b"otros") == (400, "hash_mismatch")
    assert err(rig.node.get_artifact, ids.sha256_hex(b"no esta")) == (503, "artifact_unavailable")


# ------------------------------------------------------------------------------------------ reinicio
def test_restarting_the_node_recovers_everything_from_the_wal(rig):
    jid = rig.job()["job_id"]
    asg = rig.node.request_job("w1")
    rig.train("w1", asg, 2)
    before = rig.node.state.snapshot()
    rig.boot()
    assert rig.node.state.snapshot() == before
    # el worker sigue vivo: el attempt recibe un plazo nuevo y continúa
    assert rig.node.renew_lease("w1", asg.attempt_id) == C.RENEW_CONTINUE
    rig.train("w1", asg)
    assert rig.finish("w1", asg)[0] == C.COMPLETE_OK
    assert rig.node.get_job(CLIENT, jid)["estado"] == C.COMPLETADO
    # y los contadores siguen donde estaban: nada se reescribe con el mismo id
    ids_ = [e.entry_id for e in WALStore(rig.tmp / "wal.csv").load()]
    assert len(ids_) == len(set(ids_))


def test_after_a_restart_a_dead_worker_loses_its_job_to_another(rig):
    jid = rig.job()["job_id"]
    asg = rig.node.request_job("w1")
    rig.train("w1", asg, 1)
    rig.boot()
    rig.clock[0] += rig.cfg.lease_duration_ms + rig.cfg.epsilon_ms + 1
    assert rig.node.request_job("w2") is None                    # perdido: se espera el retardo de reasignación
    rig.clock[0] += 2 * rig.cfg.t_sync_ms
    again = rig.node.request_job("w2")
    assert (again.job_id, again.next_batch, again.attempt_id != asg.attempt_id) == (jid, 2, True)
    assert again.checkpoint_sha256 == rig.node.state.batch(jid, 1)["checkpoint_sha256"]


def test_a_truncated_last_row_is_discarded_at_startup(rig):
    rig.dataset()
    rig.node.stop()
    with open(rig.tmp / "wal.csv", "ab") as fh:
        fh.write(b"db-1,inc-1,99,1,{")
    rig.boot()
    assert rig.node.state.datasets(CLIENT)
    assert rig.job()["job_id"]                                   # y se puede seguir escribiendo


def test_a_corrupt_row_in_the_middle_stops_the_startup(rig):
    rig.dataset()
    rig.job()
    rig.node.stop()
    path = rig.tmp / "wal.csv"
    lines = path.read_bytes().split(b"\n")
    lines[0] = lines[0][:-3] + b"xyz"
    path.write_bytes(b"\n".join(lines))
    with pytest.raises(Exception) as info:
        rig.boot()
    assert type(info.value).__name__ == "WALCorruptedError"


def test_the_entries_are_written_by_this_node_and_incarnation(rig):
    rig.job()
    entries = WALStore(rig.tmp / "wal.csv").load()
    assert {(e.entry_id[0], e.entry_id[1]) for e in entries} == {("db-1", "inc-1")}
    assert [e.entry_id[2] for e in entries] == [1, 2]
    assert all(e.payload["at"] == 5_000 for e in entries)


def test_stop_closes_the_wal_file(rig):
    rig.dataset()
    assert rig.node.wal._fd is not None
    rig.node.stop()
    assert rig.node.wal._fd is None


def test_start_and_stop_close_the_wal_and_can_repeat(rig):
    rig.node.stop()
    rig.node.stop()
    rig.node.start()
    assert rig.node.ping() == {"status": "ok"}
