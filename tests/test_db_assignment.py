"""Asignación de trabajos (db/assignment.py, DB-10), con la pila real de una DB: WAL en disco, estado derivado,
camino de escritura y almacén de artefactos. Solo el reloj es falso, así que los leases se prueban en milisegundos.

Lo que debe cumplirse (Hito 1): un job se completa con uno o varios workers, matar un worker no pierde el trabajo
y reiniciar la DB lo recupera todo del WAL.
"""
import dataclasses
import random
import threading

import pytest

from distriml.common import catalog, constants as C, ids
from distriml.common.artifacts import ArtifactStore
from distriml.common.config import Config
from distriml.common.errors import ContractError
from distriml.db import scheduler, wal as W
from distriml.db.assignment import Assigner
from distriml.db.state import DerivedState
from distriml.db.wal import WALStore
from distriml.db.write_path import WritePath
from tests.helpers.wal_sim import CLIENT, dataset, job

MD = next(iter(catalog.CATALOG))                       # un model_def_id real del catálogo
DS = ids.derive_dataset_id(CLIENT, "req-ds")
LEASE, EPS, SYNC = 10_000, 1_000, 2_000                 # valores por defecto de Config


class Rig:
    """Una DB completa (WAL + estado + escritura + artefactos + asignación) con reloj falso. `boot()` la reinicia
    desde el disco, como lo haría el arranque del nodo."""

    def __init__(self, tmp_path, **cfg):
        self.tmp = tmp_path
        self.cfg = dataclasses.replace(Config(), data_dir=tmp_path, **cfg)
        self.clock = [0]
        self.store = ArtifactStore(tmp_path)
        self.wal = None
        self.boot()
        self.ds_sha = self.put(b"dataset-bytes")
        self.write.submit(W.DATASET_CREATED, dataset(DS, sha=self.ds_sha), key=DS)

    def boot(self):
        if self.wal is not None:
            self.wal.close()
        self.wal = WALStore(self.tmp / "wal.csv")
        self.state = DerivedState()
        self.state.apply_many(self.wal.load())
        self.write = WritePath("db-1", "i1", self.wal, self.state, now_ms=lambda: 1000 + self.clock[0])
        self.a = Assigner(self.cfg, self.write, self.state, self.store, clock=lambda: self.clock[0])

    def put(self, data: bytes) -> str:
        sha = ids.sha256_hex(data)
        self.store.put(sha, data)
        return sha

    def add_job(self, req="req-job", total=3, **extra) -> str:
        jid = ids.derive_job_id(CLIENT, req)
        self.write.submit(W.JOB_CREATED, job(jid, dataset_id=DS, total=total, model_def_id=MD, **extra), key=jid)
        return jid

    def on_disk(self):
        return WALStore(self.tmp / "wal.csv").load()

    def ops(self):
        return [e.op for e in self.on_disk()]

    def job(self, jid):
        return self.state.job(jid)

    def ckpt(self, worker, asg, k, metrics=None):
        """Sube el artefacto del batch k y confirma el checkpoint."""
        sha = self.put(f"ckpt-{asg.attempt_id}-{k}".encode())
        return self.a.upload_checkpoint(worker, asg.attempt_id, k, sha, metrics or {"loss": 0.1 * k})

    def train(self, worker, asg, upto):
        for k in range(asg.next_batch, upto + 1):
            assert self.ckpt(worker, asg, k) == C.CKPT_CONFIRMED

    def finish(self, worker, asg):
        sha = self.put(f"model-{asg.attempt_id}".encode())
        return self.a.complete_job(worker, asg.attempt_id, sha, {"accuracy": 0.9})


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


# ------------------------------------------------------------------------------------------ registro
def test_register_worker_returns_the_renewal_times(rig):
    cfg = rig.a.register_worker("w1")
    assert (cfg.worker_id, cfg.renew_interval_ms, cfg.lease_duration_ms) == (
        "w1", rig.cfg.renew_interval_ms, rig.cfg.lease_duration_ms)


@pytest.mark.parametrize("bad", ["", None, 5, ["w"]])
def test_an_invalid_worker_id_is_a_400(rig, bad):
    for call in (rig.a.register_worker, rig.a.request_job):
        with pytest.raises(ContractError) as err:
            call(bad)
        assert (err.value.status, err.value.reason) == (400, "invalid_worker_id")
    assert W.JOB_ASSIGNED not in rig.ops()


# ------------------------------------------------------------------------------------------ request_job
def test_no_pending_job_means_no_work(rig):
    assert rig.a.request_job("w1") is None


def test_the_assignment_has_everything_the_worker_needs_and_is_in_the_wal_before_it_returns(rig):
    jid = rig.add_job(total=4)
    asg = rig.a.request_job("w1")
    assert (asg.job_id, asg.next_batch, asg.total_batches, asg.checkpoint_sha256) == (jid, 1, 4, None)
    assert asg.dataset_sha256 == rig.ds_sha and asg.lease_duration_ms == LEASE
    assert asg.algorithm == catalog.get(MD).algorithm and asg.hyperparams == {"epochs": 1, "batch_size": 4, "seed": 1}
    assert set(asg.dataset_meta) == {"n_rows", "n_features", "classes", "feature_mean", "feature_std"}
    entry = rig.on_disk()[-1]                                           # un arranque nuevo ya la ve
    assert entry.op == W.JOB_ASSIGNED and entry.payload["attempt_id"] == asg.attempt_id
    assert (entry.payload["worker_id"], entry.payload["lease_duration_ms"], entry.payload["base"]) == ("w1", LEASE, None)
    v = rig.job(jid)
    assert (v["estado"], v["attempt_vigente"]) == (C.EN_EJECUCION, asg.attempt_id)


def test_one_job_goes_to_one_worker(rig):
    rig.add_job()
    assert rig.a.request_job("w1") is not None and rig.a.request_job("w2") is None


def test_the_oldest_pending_job_goes_first(rig):
    late = rig.add_job("late", at=5000)
    early = rig.add_job("early", at=2000)
    assert rig.a.request_job("w1").job_id == early
    assert rig.a.request_job("w2").job_id == late


def test_a_job_whose_dataset_is_not_in_the_store_waits_until_it_is(tmp_path):
    rig = Rig(tmp_path)
    missing = ids.sha256_hex(b"otro-dataset")
    other_ds = ids.derive_dataset_id(CLIENT, "req-ds2")
    rig.write.submit(W.DATASET_CREATED, dataset(other_ds, sha=missing), key=other_ds)
    jid = ids.derive_job_id(CLIENT, "req-x")
    rig.write.submit(W.JOB_CREATED, job(jid, dataset_id=other_ds, model_def_id=MD, at=1), key=jid)   # el más antiguo
    ok = rig.add_job("req-ok")
    assert rig.a.request_job("w1").job_id == ok                          # se salta el que no puede arrancar
    rig.put(b"otro-dataset")
    assert rig.a.request_job("w2").job_id == jid


def fail_after(rig, worker, asg, upto):
    rig.train(worker, asg, upto)
    rig.a.report_failure(worker, asg.attempt_id, "boom")


def lost_entries(rig):
    return [e for e in rig.on_disk() if e.op == W.ATTEMPT_REVOKED and "lost_batch" in e.payload]


def test_a_lost_starting_checkpoint_makes_the_job_retreat_to_the_last_one_that_survives(rig):
    jid = rig.add_job(total=5)
    asg = rig.a.request_job("w1")
    fail_after(rig, "w1", asg, 3)
    sha = {k: rig.state.batch(jid, k)["checkpoint_sha256"] for k in (1, 2, 3)}
    rig.store.delete(sha[3])                                              # el artefacto de partida se perdió
    again = rig.a.request_job("w2")
    assert (again.next_batch, again.checkpoint_sha256) == (3, sha[2])      # no espera ni empieza de cero
    assert rig.job(jid)["last_confirmed_batch"] == 2
    (lost,) = lost_entries(rig)
    assert (lost.payload["attempt_id"], lost.payload["lost_batch"], lost.payload["reason"]) == (
        asg.attempt_id, 3, C.ARTIFACT_UNAVAILABLE)
    assert [b["batch_idx"] for b in rig.state.batches(jid)] == [1, 2]
    j = rig.job(jid)
    assert (j["attempts_count"], j["lost_count"], j["unstarted_count"]) == (1, 0, 0)    # solo cuenta el error del worker


def test_the_retreat_goes_back_across_several_lost_checkpoints_and_attempts(rig):
    jid = rig.add_job(total=6)
    first = rig.a.request_job("w1")
    fail_after(rig, "w1", first, 2)
    second = rig.a.request_job("w2")
    assert second.next_batch == 3
    fail_after(rig, "w2", second, 4)
    sha = {k: rig.state.batch(jid, k)["checkpoint_sha256"] for k in (2, 3, 4)}
    rig.store.delete(sha[4])
    rig.store.delete(sha[3])
    third = rig.a.request_job("w3")
    assert (third.next_batch, third.checkpoint_sha256) == (3, sha[2])
    assert len(lost_entries(rig)) == 2
    assert rig.job(jid)["last_confirmed_batch"] == 2
    rig.train("w3", third, 6)
    assert rig.finish("w3", third) == C.COMPLETE_OK
    assert rig.job(jid)["estado"] == C.COMPLETADO


def test_if_no_checkpoint_survives_the_job_starts_again_from_zero(rig):
    jid = rig.add_job(total=4)
    asg = rig.a.request_job("w1")
    fail_after(rig, "w1", asg, 2)
    for k in (1, 2):
        rig.store.delete(rig.state.batch(jid, k)["checkpoint_sha256"])
    again = rig.a.request_job("w2")
    assert (again.next_batch, again.checkpoint_sha256) == (1, None)
    assert rig.job(jid)["last_confirmed_batch"] == 0 and rig.state.batches(jid) == []


def test_an_artifact_that_is_still_there_causes_no_retreat(rig):
    jid = rig.add_job(total=4)
    asg = rig.a.request_job("w1")
    fail_after(rig, "w1", asg, 2)
    again = rig.a.request_job("w2")
    assert again.next_batch == 3 and lost_entries(rig) == []


def test_if_the_retreat_cannot_be_recorded_the_request_returns_instead_of_looping(rig, monkeypatch):
    jid = rig.add_job(total=4)
    asg = rig.a.request_job("w1")
    fail_after(rig, "w1", asg, 2)
    rig.store.delete(rig.state.batch(jid, 2)["checkpoint_sha256"])
    monkeypatch.setattr(rig.write, "as_ca", lambda *a, **k: None)         # la escritura "no tiene efecto"
    assert rig.a.request_job("w2") is None                                 # el job espera; no se queda en bucle


def test_the_retreat_survives_a_restart_and_is_not_written_twice(rig):
    jid = rig.add_job(total=5)
    asg = rig.a.request_job("w1")
    fail_after(rig, "w1", asg, 3)
    rig.store.delete(rig.state.batch(jid, 3)["checkpoint_sha256"])
    rig.a.request_job("w2")
    rig.a.report_failure("w2", rig.state.job(jid)["attempt_vigente"], "boom")
    rig.boot()
    rig.clock[0] += 10 * SYNC
    again = rig.a.request_job("w3")
    assert again.next_batch == 3 and len(lost_entries(rig)) == 1
    assert rig.job(jid)["last_confirmed_batch"] == 2


def test_a_worker_that_cannot_fetch_an_artifact_the_db_still_has_gets_a_retry_not_a_retreat(rig):
    jid = rig.add_job(total=4)
    asg = rig.a.request_job("w1")
    fail_after(rig, "w1", asg, 2)
    again = rig.a.request_job("w2")
    rig.a.report_unavailable("w2", again.attempt_id, again.checkpoint_sha256)
    assert lost_entries(rig) == [] and rig.job(jid)["unstarted_count"] == 1
    rig.clock[0] += 10 * SYNC
    assert rig.a.request_job("w3").next_batch == 3


def test_a_failed_wal_write_leaves_the_job_pending_and_the_error_reaches_the_worker(tmp_path):
    rig = Rig(tmp_path)
    jid = rig.add_job()
    down = [True]
    rig.write._current_ca = lambda: None if down[0] else "db-1"          # el CA pierde su lease
    with pytest.raises(ContractError) as err:
        rig.a.request_job("w1")
    assert (err.value.status, err.value.reason) == (503, "no_ca")
    assert rig.job(jid)["estado"] == C.PENDIENTE and W.JOB_ASSIGNED not in rig.ops()
    down[0] = False
    assert rig.a.request_job("w1").job_id == jid


def test_two_workers_asking_at_once_for_one_job_never_both_get_it(tmp_path):
    rig = Rig(tmp_path)
    rig.add_job()
    got, barrier = [], threading.Barrier(8)

    def ask(i):
        barrier.wait()
        got.append(rig.a.request_job(f"w{i}"))

    ts = [threading.Thread(target=ask, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sum(g is not None for g in got) == 1 and rig.ops().count(W.JOB_ASSIGNED) == 1


# ------------------------------------------------------------------------------------------ leases
def test_renewing_keeps_the_attempt_and_an_unknown_one_is_revoked(rig):
    rig.add_job()
    asg = rig.a.request_job("w1")
    assert rig.a.renew_lease("w1", asg.attempt_id) == C.RENEW_CONTINUE
    for bad in ("no-existe", "", None, 7):
        assert rig.a.renew_lease("w1", bad) == C.RENEW_REVOKED


def test_the_lease_expires_only_after_renew_plus_lease_plus_margin(rig):
    jid = rig.add_job()
    asg = rig.a.request_job("w1")
    rig.clock[0] = LEASE + EPS                                           # justo en el plazo: aún vigente
    assert rig.a.renew_lease("w1", asg.attempt_id) == C.RENEW_CONTINUE
    rig.clock[0] += LEASE + EPS + 1                                      # y renovar movió el plazo
    rig.a.reap()
    assert rig.job(jid)["estado"] == C.PENDIENTE
    assert rig.a.renew_lease("w1", asg.attempt_id) == C.RENEW_REVOKED


def test_an_attempt_that_never_renewed_is_never_started_and_does_not_spend_the_loss_budget(rig):
    jid = rig.add_job()
    asg = rig.a.request_job("w1")
    rig.clock[0] = LEASE + EPS
    rig.a.reap()
    assert rig.job(jid)["estado"] == C.EN_EJECUCION                      # aún no
    rig.clock[0] += 1
    rig.a.reap()
    v = rig.job(jid)
    assert (v["estado"], v["lost_count"], v["unstarted_count"]) == (C.PENDIENTE, 0, 1)
    assert v["attempts"][0]["revoke_reason"] == C.NEVER_STARTED
    assert rig.a.request_job("w2") is not None                           # y se puede reasignar enseguida


def test_a_lost_worker_is_revoked_as_lost_and_the_job_waits_a_backoff_before_reassignment(rig):
    jid = rig.add_job(total=5)
    asg = rig.a.request_job("w1")
    rig.clock[0] = 1_000
    rig.train("w1", asg, 2)                                              # arrancó: ya cuenta como pérdida
    deadline = 1_000 + LEASE + EPS
    rig.clock[0] = deadline + 1
    assert rig.a.request_job("w2") is None                               # revoca, pero espera 2^1 × t_sync
    v = rig.job(jid)
    assert (v["estado"], v["lost_count"], v["attempts"][0]["revoke_reason"]) == (C.PENDIENTE, 1, C.WORKER_LOST)
    rig.clock[0] = deadline + scheduler.backoff_ms(1, SYNC) - 1          # el retardo cuenta desde el vencimiento
    assert rig.a.request_job("w2") is None
    rig.clock[0] += 1
    asg2 = rig.a.request_job("w2")
    assert asg2.next_batch == 3 and asg2.checkpoint_sha256 == rig.state.batch(jid, 2)["checkpoint_sha256"]
    entry = rig.on_disk()[-1]
    assert entry.payload["base"] == [asg.attempt_id, 2]                  # continúa la cadena del attempt perdido


def test_the_backoff_doubles_with_every_loss(rig):
    jid = rig.add_job(total=9)
    t = 0
    for loss in (1, 2, 3):
        rig.clock[0] = t
        asg = rig.a.request_job("w")
        assert asg is not None
        rig.clock[0] = t + 10
        assert rig.a.renew_lease("w", asg.attempt_id) == C.RENEW_CONTINUE      # arrancó
        expired = t + 10 + LEASE + EPS
        rig.clock[0] = expired + 1
        assert rig.a.request_job("other") is None
        wait = scheduler.backoff_ms(loss, SYNC)
        assert wait == 2 ** loss * SYNC
        rig.clock[0] = expired + wait - 1
        assert rig.a.request_job("other") is None
        t = expired + wait
    assert rig.job(jid)["lost_count"] == 3


def test_a_lease_check_does_not_touch_an_attempt_that_something_else_already_closed(rig):
    jid = rig.add_job()
    asg = rig.a.request_job("w1")
    rig.write.as_ca(W.ATTEMPT_REVOKED, {"job_id": jid, "attempt_id": asg.attempt_id, "reason": C.CANCEL})
    rig.write.as_ca(W.JOB_CANCELLED, {"job_id": jid})
    before = len(rig.on_disk())
    rig.clock[0] = 10 * LEASE
    rig.a.reap()
    assert len(rig.on_disk()) == before                                  # nada que revocar
    assert asg.attempt_id not in rig.a._last_renew_ms and asg.attempt_id not in rig.a._started
    assert rig.a.renew_lease("w1", asg.attempt_id) == C.RENEW_REVOKED


# ------------------------------------------------------------------------------------------ checkpoints
def test_a_checkpoint_waits_for_its_artifact_then_is_confirmed_and_retries_are_idempotent(rig):
    jid = rig.add_job()
    asg = rig.a.request_job("w1")
    sha = ids.sha256_hex(b"ckpt-1")
    assert rig.a.upload_checkpoint("w1", asg.attempt_id, 1, sha, {"loss": 1.0}) == C.CKPT_RETRY
    assert W.BATCH_CONFIRMED not in rig.ops()
    rig.put(b"ckpt-1")
    assert rig.a.upload_checkpoint("w1", asg.attempt_id, 1, sha, {"loss": 1.0}) == C.CKPT_CONFIRMED
    n = len(rig.on_disk())
    assert rig.a.upload_checkpoint("w1", asg.attempt_id, 1, sha, {"loss": 1.0}) == C.CKPT_CONFIRMED
    assert len(rig.on_disk()) == n                                       # el reintento no escribe otra entrada
    assert rig.job(jid)["last_confirmed_batch"] == 1 and rig.state.batch(jid, 1)["metrics"] == {"loss": 1.0}


@pytest.mark.parametrize("idx", [2, 0, -1, 4, 99, True, "1", 1.0, None])
def test_only_the_next_batch_in_range_is_accepted(rig, idx):
    jid = rig.add_job(total=3)
    asg = rig.a.request_job("w1")
    sha = rig.put(b"x")
    expected = C.CKPT_REJECTED
    assert rig.a.upload_checkpoint("w1", asg.attempt_id, idx, sha, {}) == expected
    assert rig.job(jid)["last_confirmed_batch"] == 0 and W.BATCH_CONFIRMED not in rig.ops()


def test_a_batch_past_the_end_is_rejected(rig):
    jid = rig.add_job(total=2)
    asg = rig.a.request_job("w1")
    rig.train("w1", asg, 2)
    assert rig.a.upload_checkpoint("w1", asg.attempt_id, 3, rig.put(b"y"), {}) == C.CKPT_REJECTED
    assert rig.job(jid)["last_confirmed_batch"] == 2


@pytest.mark.parametrize("metrics", [None, [], "x", {"loss": float("nan")}, {"loss": float("inf")}, {"f": object()}])
def test_invalid_metrics_are_a_400_and_write_nothing(rig, metrics):
    rig.add_job()
    asg = rig.a.request_job("w1")
    with pytest.raises(ContractError) as err:
        rig.a.upload_checkpoint("w1", asg.attempt_id, 1, rig.put(b"z"), metrics)
    assert (err.value.status, err.value.reason) == (400, "invalid_metrics") and W.BATCH_CONFIRMED not in rig.ops()


def test_a_revoked_or_unknown_attempt_cannot_upload(rig):
    rig.add_job()
    asg = rig.a.request_job("w1")
    rig.clock[0] = 5 * LEASE                                              # el lease venció; nadie llamó a reap()
    assert rig.ckpt("w1", asg, 1) == C.CKPT_REJECTED
    assert rig.a.upload_checkpoint("w1", "no-existe", 1, rig.put(b"q"), {}) == C.CKPT_REJECTED


def test_an_invalid_sha_is_a_400(rig):
    rig.add_job()
    asg = rig.a.request_job("w1")
    with pytest.raises(ContractError) as err:
        rig.a.upload_checkpoint("w1", asg.attempt_id, 1, "no-es-un-hash", {})
    assert err.value.status == 400


def test_uploading_a_checkpoint_counts_as_a_sign_of_life(rig):
    jid = rig.add_job(total=9)
    asg = rig.a.request_job("w1")
    for k in range(1, 5):                                                 # cada batch tarda casi todo el lease
        rig.clock[0] += LEASE
        assert rig.ckpt("w1", asg, k) == C.CKPT_CONFIRMED
    assert rig.job(jid)["attempt_vigente"] == asg.attempt_id
    rig.clock[0] += LEASE + EPS + 1
    rig.a.reap()
    assert rig.job(jid)["attempts"][0]["revoke_reason"] == C.WORKER_LOST   # confirmó batches: ya había arrancado


# ------------------------------------------------------------------------------------------ cierre
def test_completing_creates_the_model_with_the_attempt_as_version(rig):
    jid = rig.add_job(total=2)
    asg = rig.a.request_job("w1")
    rig.train("w1", asg, 2)
    assert rig.finish("w1", asg) == C.COMPLETE_OK
    v = rig.job(jid)
    mid = ids.derive_model_id(jid)
    assert (v["estado"], v["model_id"], v["canonical_version_id"], v["attempt_vigente"]) == (
        C.COMPLETADO, mid, asg.attempt_id, None)
    assert rig.state.model(mid)["canonical_version_id"] == asg.attempt_id and rig.state.models(CLIENT)
    assert rig.state.model_version(mid, asg.attempt_id)["metrics"] == {"accuracy": 0.9}
    assert asg.attempt_id not in rig.a._last_renew_ms and asg.attempt_id not in rig.a._started
    assert rig.a.renew_lease("w1", asg.attempt_id) == C.RENEW_REVOKED     # el attempt terminó
    n = len(rig.on_disk())
    assert rig.finish("w1", asg) == C.COMPLETE_OK and len(rig.on_disk()) == n     # reintento idempotente


def test_completing_before_the_last_batch_is_rejected(rig):
    jid = rig.add_job(total=3)
    asg = rig.a.request_job("w1")
    rig.train("w1", asg, 2)
    assert rig.finish("w1", asg) == C.COMPLETE_REJECTED
    assert rig.job(jid)["estado"] == C.EN_EJECUCION and W.JOB_COMPLETED not in rig.ops()


def test_completing_without_the_model_artifact_is_a_503_and_changes_nothing(rig):
    jid = rig.add_job(total=1)
    asg = rig.a.request_job("w1")
    rig.train("w1", asg, 1)
    with pytest.raises(ContractError) as err:
        rig.a.complete_job("w1", asg.attempt_id, ids.sha256_hex(b"no-subido"), {"accuracy": 1})
    assert (err.value.status, err.value.reason) == (503, "artifact_unavailable")
    assert rig.job(jid)["estado"] == C.EN_EJECUCION


@pytest.mark.parametrize("metrics", [None, {"a": float("nan")}])
def test_invalid_final_metrics_are_a_400(rig, metrics):
    rig.add_job(total=1)
    asg = rig.a.request_job("w1")
    rig.train("w1", asg, 1)
    with pytest.raises(ContractError) as err:
        rig.a.complete_job("w1", asg.attempt_id, rig.put(b"m"), metrics)
    assert err.value.reason == "invalid_metrics"


def test_an_attempt_whose_lease_expired_cannot_complete_even_with_every_batch_confirmed(rig):
    jid = rig.add_job(total=2)
    asg = rig.a.request_job("w1")
    rig.train("w1", asg, 2)
    model = rig.put(b"modelo-final")
    rig.clock[0] = 5 * LEASE                                              # sin renovar; nadie llamó a reap()
    assert rig.a.complete_job("w1", asg.attempt_id, model, {"accuracy": 1}) == C.COMPLETE_REJECTED
    v = rig.job(jid)
    assert v["estado"] == C.PENDIENTE and W.JOB_COMPLETED not in rig.ops()
    assert v["attempts"][0]["revoke_reason"] == C.WORKER_LOST


def test_a_stale_attempt_cannot_complete_a_job_somebody_else_now_runs(rig):
    jid = rig.add_job(total=1)
    old = rig.a.request_job("w1")
    rig.clock[0] = 5 * LEASE
    new = rig.a.request_job("w2")                                         # w1 se perdió; w2 toma el job
    assert new is not None and new.attempt_id != old.attempt_id
    assert rig.finish("w1", old) == C.COMPLETE_REJECTED
    assert rig.job(jid)["attempt_vigente"] == new.attempt_id


# ------------------------------------------------------------------------------------------ presupuestos
def test_a_training_error_revokes_the_attempt_and_the_job_is_retried_at_once(rig):
    jid = rig.add_job()
    asg = rig.a.request_job("w1")
    rig.a.report_failure("w1", asg.attempt_id, "boom")
    assert asg.attempt_id not in rig.a._last_renew_ms
    v = rig.job(jid)
    assert (v["estado"], v["attempts_count"], v["attempts"][0]["revoke_reason"]) == (C.PENDIENTE, 1, C.WORKER_ERROR)
    assert rig.a.request_job("w2") is not None                            # sin retardo: no es una pérdida


def test_the_error_budget_ends_in_a_failed_job_that_is_never_assigned_again(tmp_path):
    rig = Rig(tmp_path, max_attempts=3)
    jid = rig.add_job()
    for i in range(3):
        asg = rig.a.request_job("w1")
        assert asg is not None, i
        rig.a.report_failure("w1", asg.attempt_id, "boom")
    v = rig.job(jid)
    assert (v["estado"], v["attempts_count"], v["attempt_vigente"]) == (C.FALLIDO, 3, None)
    assert v["completed_at"] is not None and rig.ops().count(W.JOB_FAILED) == 1
    assert rig.a.request_job("w1") is None


def test_the_loss_budget_has_its_own_cap_and_errors_do_not_spend_it(tmp_path):
    rig = Rig(tmp_path, max_lost=2, max_attempts=2)
    jid = rig.add_job(total=9)
    t = 0
    for _ in range(2):
        rig.clock[0] = t
        asg = rig.a.request_job("w")
        assert asg is not None
        rig.a.renew_lease("w", asg.attempt_id)
        t += 10 * LEASE
        rig.clock[0] = t
        rig.a.reap()
    v = rig.job(jid)
    assert (v["estado"], v["lost_count"], v["attempts_count"]) == (C.FALLIDO, 2, 0)


def test_an_unavailable_artifact_revokes_without_spending_the_error_budget_but_has_its_own_cap(tmp_path):
    rig = Rig(tmp_path, max_unstarted=2)
    jid = rig.add_job()
    asg = rig.a.request_job("w1")
    rig.a.report_unavailable("w1", asg.attempt_id, "a" * 64)
    v = rig.job(jid)
    assert (v["estado"], v["attempts_count"], v["unstarted_count"]) == (C.PENDIENTE, 0, 1)
    assert v["attempts"][0]["revoke_reason"] == C.ARTIFACT_UNAVAILABLE
    asg = rig.a.request_job("w1")
    rig.a.report_unavailable("w1", asg.attempt_id, "a" * 64)
    assert rig.job(jid)["estado"] == C.FALLIDO and rig.a.request_job("w1") is None


def test_reports_about_an_attempt_that_is_not_current_are_ignored(rig):
    jid = rig.add_job()
    asg = rig.a.request_job("w1")
    rig.a.report_failure("w1", "no-existe", "x")
    rig.a.report_unavailable("w1", "no-existe", "a" * 64)
    rig.a.report_failure("w1", asg.attempt_id, "x")
    n = len(rig.on_disk())
    rig.a.report_failure("w1", asg.attempt_id, "otra vez")                # ya revocado: no cuenta dos veces
    assert len(rig.on_disk()) == n and rig.job(jid)["attempts_count"] == 1


def test_a_pending_job_over_budget_after_a_crash_is_failed_instead_of_assigned(tmp_path):
    rig = Rig(tmp_path, max_attempts=2)
    jid = rig.add_job()
    for i in range(2):                                                    # dos errores escritos; el JOB_FAILED nunca llegó
        aid = f"a{i}"
        rig.write.as_ca(W.JOB_ASSIGNED, {"job_id": jid, "attempt_id": aid, "worker_id": "w", "lease_duration_ms": LEASE,
                                         "base": None})
        rig.write.as_ca(W.ATTEMPT_REVOKED, {"job_id": jid, "attempt_id": aid, "reason": C.WORKER_ERROR})
    assert rig.job(jid)["estado"] == C.PENDIENTE
    assert rig.a.request_job("w1") is None
    assert rig.job(jid)["estado"] == C.FALLIDO and rig.ops().count(W.JOB_FAILED) == 1
    assert rig.a.request_job("w1") is None and rig.ops().count(W.JOB_FAILED) == 1


def test_the_budget_rule_agrees_with_the_sequential_scheduler_rule(tmp_path):
    """El prototipo cuenta revocación a revocación; aquí se comparan los totales derivados. Deben decidir FALLIDO
    exactamente en el mismo punto, sea cual sea la secuencia de motivos."""
    rig = Rig(tmp_path)
    rnd = random.Random(4)
    reasons = [C.WORKER_ERROR, C.WORKER_LOST, C.NEVER_STARTED, C.ARTIFACT_UNAVAILABLE]
    for _ in range(300):
        limits = dict(max_attempts=rnd.randint(1, 4), max_lost=rnd.randint(1, 4), max_unstarted=rnd.randint(1, 4))
        a = l = u = 0
        a_cfg = Assigner(dataclasses.replace(rig.cfg, **limits), rig.write, rig.state, rig.store)
        for reason in rnd.choices(reasons, k=rnd.randint(1, 12)):
            u += reason in (C.NEVER_STARTED, C.ARTIFACT_UNAVAILABLE)
            state, a, l = scheduler.next_state_after_revocation(
                reason, a, l, limits["max_attempts"], limits["max_lost"], u, limits["max_unstarted"])
            counts = {"attempts_count": a, "lost_count": l, "unstarted_count": u}
            assert (state == C.FALLIDO) == a_cfg._exhausted(counts), (reason, counts, limits)
            if state == C.FALLIDO:
                break


# ------------------------------------------------------------------------------------------ cancelación
def test_a_cancelled_job_stops_renewing(rig):
    jid = rig.add_job()
    asg = rig.a.request_job("w1")
    rig.write.as_ca(W.ATTEMPT_REVOKED, {"job_id": jid, "attempt_id": asg.attempt_id, "reason": C.CANCEL})
    rig.write.as_ca(W.JOB_CANCELLED, {"job_id": jid})
    assert rig.a.renew_lease("w1", asg.attempt_id) == C.RENEW_REVOKED
    assert rig.ckpt("w1", asg, 1) == C.CKPT_REJECTED
    assert rig.a.request_job("w2") is None and rig.job(jid)["estado"] == C.CANCELADO


# ------------------------------------------------------------------------------------------ reinicio
def test_after_a_restart_the_attempt_in_flight_gets_a_fresh_lease_and_its_worker_keeps_going(tmp_path):
    rig = Rig(tmp_path)
    jid = rig.add_job(total=4)
    asg = rig.a.request_job("w1")
    rig.train("w1", asg, 2)
    rig.clock[0] = 50 * LEASE                                             # la DB estuvo caída mucho tiempo
    rig.boot()
    assert rig.job(jid)["attempt_vigente"] == asg.attempt_id
    rig.a.reap()
    assert rig.job(jid)["attempt_vigente"] == asg.attempt_id              # el plazo se cuenta desde el arranque
    assert rig.a.renew_lease("w1", asg.attempt_id) == C.RENEW_CONTINUE
    assert rig.ckpt("w1", asg, 3) == C.CKPT_CONFIRMED


def test_after_a_restart_an_attempt_that_had_batches_is_lost_and_one_that_had_none_never_started(tmp_path):
    rig = Rig(tmp_path)
    j1, j2 = rig.add_job("r1", at=2000), rig.add_job("r2", at=3000)
    a1, a2 = rig.a.request_job("w1"), rig.a.request_job("w2")
    rig.train("w1", a1, 1)
    rig.boot()
    rig.clock[0] = 20 * LEASE
    rig.a.reap()
    assert rig.job(j1)["attempts"][0]["revoke_reason"] == C.WORKER_LOST
    assert rig.job(j2)["attempts"][0]["revoke_reason"] == C.NEVER_STARTED


def test_a_worker_dying_mid_job_loses_no_work_and_a_restarted_db_recovers_everything_from_the_wal(tmp_path):
    """El criterio de «hecho» del Hito 1, de extremo a extremo y con una DB."""
    rig = Rig(tmp_path)
    jid = rig.add_job(total=4)
    w1 = rig.a.request_job("w1")
    rig.clock[0] = 100
    rig.train("w1", w1, 2)                                                # w1 confirma los batches 1 y 2 y muere
    rig.clock[0] = 100 + LEASE + EPS + 1 + scheduler.backoff_ms(1, SYNC)
    w2 = rig.a.request_job("w2")                                          # w2 continúa desde el batch 3
    assert (w2.next_batch, w2.attempt_id != w1.attempt_id) == (3, True)
    assert w2.checkpoint_sha256 == rig.state.batch(jid, 2)["checkpoint_sha256"]
    rig.train("w2", w2, 3)

    rig.boot()                                                            # la DB se cae y vuelve: el WAL lo tiene todo
    v = rig.job(jid)
    assert (v["estado"], v["last_confirmed_batch"], v["attempt_vigente"]) == (C.EN_EJECUCION, 3, w2.attempt_id)
    assert rig.a.renew_lease("w2", w2.attempt_id) == C.RENEW_CONTINUE
    assert rig.ckpt("w2", w2, 4) == C.CKPT_CONFIRMED
    assert rig.finish("w2", w2) == C.COMPLETE_OK

    final = rig.job(jid)
    assert final["estado"] == C.COMPLETADO and final["canonical_version_id"] == w2.attempt_id
    assert [(a["attempt_id"], a["revoke_reason"]) for a in final["attempts"]] == [
        (w1.attempt_id, C.WORKER_LOST), (w2.attempt_id, None)]
    assert [(b["attempt_id"], b["batch_idx"]) for b in rig.state.batches(jid)] == [
        (w1.attempt_id, 1), (w1.attempt_id, 2), (w2.attempt_id, 3), (w2.attempt_id, 4)]
    again = DerivedState()                                                # y un replay nuevo da el mismo estado
    again.apply_many(WALStore(tmp_path / "wal.csv").load())
    assert again.snapshot() == rig.state.snapshot()
