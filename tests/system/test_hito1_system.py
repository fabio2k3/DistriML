"""Pruebas de sistema del Hito 1: una DB y varios workers como procesos reales, hablando HTTP de verdad.

Cubren el "hecho cuando" del Hito 1: (1) una DB y dos workers completan un job desde la consola; (2) matar un worker
no pierde trabajo; (3) reiniciar la DB recupera el estado desde el WAL. Son lentas (arrancan procesos): `pytest -m system`
las ejecuta solas y `pytest -m "not system"` las excluye.
"""
import csv
import io
import shutil
import time
from pathlib import Path

import pytest

from distriml.client.http import ApiClient, ApiError
from distriml.common.constants import COMPLETADO, TERMINAL_STATES
from tests.system.cluster import Cluster

pytestmark = pytest.mark.system
SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"
CLIENT = "a" * 64
OTHER = "b" * 64


def wait_for(fn, timeout=60.0, every=0.3, what="condición"):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = fn()
        if last:
            return last
        time.sleep(every)
    raise TimeoutError(f"{what} no se cumplió en {timeout}s")


def model_def(client, algorithm):
    return next(d["model_def_id"] for d in client.models() if d["algorithm"] == algorithm)


def wait_terminal(client, job_id, timeout=90.0):
    return wait_for(lambda: (j := client.job(job_id))["estado"] in TERMINAL_STATES and j, timeout, what="job terminal")


def big_dataset(rows=600) -> bytes:
    """Dataset más largo que iris para que el job dure lo suficiente como para matar un worker a mitad."""
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["a", "b", "c", "label"])
    for i in range(rows):
        w.writerow([i % 7, (i * 3) % 11, (i * 5) % 13, i % 2])
    return out.getvalue().encode()


@pytest.fixture
def cluster(tmp_path):
    c = Cluster(tmp_path, n_workers=2)
    try:
        yield c
    except BaseException:
        print(c.logs())
        raise
    finally:
        c.stop()


@pytest.fixture
def client(cluster):
    c = ApiClient(cluster.url, CLIENT, retry_wait=0.3, max_retries=8)
    yield c
    c.close()


def start_and_wait_workers(cluster):
    cluster.start()
    wait_for(lambda: all("registrado en la DB" in w.log() for w in cluster.workers), 30, what="workers registrados")


def test_one_db_two_workers_complete_a_job_and_serve_predictions(cluster, client):
    start_and_wait_workers(cluster)
    ds = client.upload_dataset("iris.csv", (SAMPLES / "iris.csv").read_bytes())
    job = client.submit_job(ds["dataset_id"], model_def(client, "sgd_logistic"), {"batch_size": 10, "epochs": 5})
    done = wait_terminal(client, job["job_id"])
    assert done["estado"] == COMPLETADO and done["last_confirmed_batch"] == done["total_batches"] == 75
    metrics = client.metrics(job["job_id"])
    assert metrics["final"]["accuracy"] > 0.6
    models = client.trained_models()
    assert [m["job_id"] for m in models] == [job["job_id"]]
    pred = client.predict(models[0]["model_id"], [5.1, 3.5, 1.4, 0.2])
    assert "prediction" in pred or "output" in pred or pred
    assert client.stats(models[0]["model_id"]) is not None


def test_two_clients_do_not_see_each_other(cluster, client):
    start_and_wait_workers(cluster)
    ds = client.upload_dataset("iris.csv", (SAMPLES / "iris.csv").read_bytes())
    other = ApiClient(cluster.url, OTHER, retry_wait=0.3)
    try:
        assert other.datasets() == [] and other.jobs() == []
        with pytest.raises(ApiError) as exc:
            other.submit_job(ds["dataset_id"], model_def(other, "sgd_logistic"))
        assert exc.value.status in (400, 404)
    finally:
        other.close()


def test_retried_submit_is_idempotent_over_http(cluster, client):
    start_and_wait_workers(cluster)
    data = (SAMPLES / "iris.csv").read_bytes()
    a = client.upload_dataset("iris.csv", data, "req-1")
    b = client.upload_dataset("iris.csv", data, "req-1")
    assert a["dataset_id"] == b["dataset_id"] and len(client.datasets()) == 1
    mid = model_def(client, "gaussian_nb")
    j1 = client.submit_job(a["dataset_id"], mid, None, "req-2")
    j2 = client.submit_job(a["dataset_id"], mid, None, "req-2")
    assert j1["job_id"] == j2["job_id"] and len(client.jobs()) == 1


def test_killing_a_worker_mid_job_loses_no_work(cluster, client):
    start_and_wait_workers(cluster)
    ds = client.upload_dataset("big.csv", big_dataset())
    job = client.submit_job(ds["dataset_id"], model_def(client, "sgd_logistic"), {"batch_size": 5, "epochs": 4})
    total = client.job(job["job_id"])["total_batches"]

    def running_worker():
        j = client.job(job["job_id"])
        return j["last_confirmed_batch"] >= 3 and j["estado"] != COMPLETADO and j
    wait_for(running_worker, 40, 0.1, "job en marcha")
    # el worker que ejecuta el attempt es el que lo tiene asignado según su propio log
    victim = wait_for(lambda: next((w for w in cluster.workers if "asignado: attempt" in w.log()), None), 20,
                      what="worker con el attempt")
    victim.kill()
    done = wait_terminal(client, job["job_id"], 120)
    assert done["estado"] == COMPLETADO and done["last_confirmed_batch"] == total
    assert done["lost_count"] >= 1                      # la DB detectó la pérdida y reasignó
    survivor = next(w for w in cluster.workers if w is not victim)
    assert "COMPLETADO" in survivor.log()               # lo terminó el otro worker
    assert len(client.trained_models()) == 1
    assert client.metrics(job["job_id"])["final"]["accuracy"] is not None


def test_killing_all_workers_then_adding_a_new_one_finishes_the_job(cluster, client):
    start_and_wait_workers(cluster)
    ds = client.upload_dataset("big.csv", big_dataset())
    job = client.submit_job(ds["dataset_id"], model_def(client, "sgd_logistic"), {"batch_size": 5, "epochs": 4})
    wait_for(lambda: client.job(job["job_id"])["last_confirmed_batch"] >= 3, 40, 0.1, "primeros batches")
    for w in cluster.workers:
        w.kill()
    time.sleep(0.5)
    # vuelve un worker con el disco vacío (nueva incarnation): retoma desde el último checkpoint confirmado
    cluster.workers[0].data_dir = cluster.workers[0].data_dir.parent / "w1-nuevo"
    cluster.workers[0].start()
    done = wait_terminal(client, job["job_id"], 120)
    assert done["estado"] == COMPLETADO


def test_db_restart_recovers_state_from_wal(cluster, client):
    start_and_wait_workers(cluster)
    ds = client.upload_dataset("iris.csv", (SAMPLES / "iris.csv").read_bytes())
    job = client.submit_job(ds["dataset_id"], model_def(client, "gaussian_nb"))
    wait_terminal(client, job["job_id"])
    before = {"datasets": client.datasets(), "jobs": client.jobs(), "models": client.trained_models()}
    assert cluster.db.terminate() == 0                 # parada ordenada
    cluster.db.start()
    cluster.wait_db()
    assert {"datasets": client.datasets(), "jobs": client.jobs(), "models": client.trained_models()} == before
    # y sigue aceptando trabajo
    j2 = client.submit_job(ds["dataset_id"], model_def(client, "perceptron"))
    assert wait_terminal(client, j2["job_id"])["estado"] == COMPLETADO


def test_db_sigkill_mid_job_then_restart_finishes_the_job(cluster, client):
    start_and_wait_workers(cluster)
    ds = client.upload_dataset("big.csv", big_dataset())
    job = client.submit_job(ds["dataset_id"], model_def(client, "sgd_logistic"), {"batch_size": 5, "epochs": 4})
    wait_for(lambda: client.job(job["job_id"])["last_confirmed_batch"] >= 3, 40, 0.1, "primeros batches")
    cluster.db.kill()                                   # cae sin avisar, disco intacto
    time.sleep(1.0)
    cluster.db.start()
    cluster.wait_db()
    done = wait_terminal(client, job["job_id"], 120)
    assert done["estado"] == COMPLETADO
    assert len(client.trained_models()) == 1
    # los workers que siguieron vivos volvieron a hablar con la DB sin reiniciarse
    assert all(w.alive() for w in cluster.workers)


def test_db_back_after_wipe_starts_empty_with_new_incarnation(cluster, client):
    import json
    start_and_wait_workers(cluster)
    ds = client.upload_dataset("iris.csv", (SAMPLES / "iris.csv").read_bytes())
    first = json.loads((cluster.db.data_dir / "node.json").read_text())["incarnation"]
    cluster.db.kill()
    shutil.rmtree(cluster.db.data_dir)                  # disco vacío
    cluster.db.start()
    cluster.wait_db()
    assert json.loads((cluster.db.data_dir / "node.json").read_text())["incarnation"] != first
    assert client.datasets() == []


def test_cancel_a_running_job(cluster, client):
    start_and_wait_workers(cluster)
    ds = client.upload_dataset("big.csv", big_dataset(2000))
    job = client.submit_job(ds["dataset_id"], model_def(client, "sgd_logistic"), {"batch_size": 2, "epochs": 10})
    wait_for(lambda: client.job(job["job_id"])["last_confirmed_batch"] >= 2, 40, 0.1, "job en marcha")
    client.cancel(job["job_id"])
    assert wait_terminal(client, job["job_id"], 30)["estado"] == "CANCELADO"
    assert client.trained_models() == []


def test_worker_added_late_takes_pending_work(cluster, client):
    cluster.start(workers=False)
    ds = client.upload_dataset("iris.csv", (SAMPLES / "iris.csv").read_bytes())
    job = client.submit_job(ds["dataset_id"], model_def(client, "gaussian_nb"))
    time.sleep(1.0)
    assert client.job(job["job_id"])["estado"] == "PENDIENTE"
    cluster.workers[0].start()
    assert wait_terminal(client, job["job_id"], 60)["estado"] == COMPLETADO


def test_graceful_stop_of_every_node_exits_zero(cluster, client):
    start_and_wait_workers(cluster)
    for w in cluster.workers:
        assert w.terminate() == 0
    assert cluster.db.terminate() == 0
