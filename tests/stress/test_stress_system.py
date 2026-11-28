"""Estrés del sistema completo y REAL: Ray + DB (actor) + 2 workers (actores) + gateway HTTP + clientes en hilos.

Reutiliza el cluster del e2e (`system`). Marcadas `ray` y `stress`: `pytest -m "ray and stress"`. Tardan varios minutos.
Cada test usa clientes propios (client_id distinto) para no mezclarse con los demás.
"""
import threading
import time

import pytest

from tests.stress.support import ALL_ALGORITHMS, make_csv, task_of
from tests.test_system_e2e import (LONG, SHORT, iris_names, kill_and_wait_back, model_def, new_client, system,  # noqa: F401
                                   wait_batches)
from tests.conftest import SAMPLES

pytestmark = [pytest.mark.ray, pytest.mark.stress]
TERMINAL = ("COMPLETADO", "FALLIDO", "CANCELADO")


def run_in_threads(targets, timeout=300):
    """Ejecuta cada callable en su hilo y devuelve la lista de (índice, excepción) de los que fallaron."""
    errors = []

    def wrap(i, fn):
        try:
            fn()
        except BaseException as exc:                    # noqa: BLE001
            errors.append((i, exc))

    threads = [threading.Thread(target=wrap, args=(i, fn)) for i, fn in enumerate(targets)]
    [t.start() for t in threads]
    deadline = time.time() + timeout
    for t in threads:
        t.join(max(0.1, deadline - time.time()))
    assert not any(t.is_alive() for t in threads), "algún hilo no terminó a tiempo"
    return errors


# ---------------------------------------------------------------------------- concurrencia
def test_ten_clients_train_all_ten_algorithms_concurrently(system):
    """10 usuarios a la vez, uno por algoritmo del catálogo, sobre 2 workers: todos acaban, cada uno ve solo lo suyo."""
    results = {}

    def user(i, algorithm):
        c = new_client(system, f"{i:x}" if i < 16 else "f")
        try:
            sample = "diabetes.csv" if task_of(algorithm) == "regression" else "iris_names.csv"
            ds = c.upload_dataset(sample, (SAMPLES / sample).read_bytes())
            job = c.submit_job(ds["dataset_id"], model_def(c, algorithm), {"batch_size": 50})
            done = c.wait_job(job["job_id"], timeout=280)
            assert done["estado"] == "COMPLETADO", (algorithm, done["estado"])
            (model,) = c.trained_models()
            c.predict(model["model_id"], [0.1] * (10 if task_of(algorithm) == "regression" else 4))
            assert len(c.jobs()) == 1 and len(c.datasets()) == 1
            results[algorithm] = done["lost_count"]
        finally:
            c.close()

    t0 = time.time()
    errors = run_in_threads([lambda i=i, a=a: user(i, a) for i, a in enumerate(ALL_ALGORITHMS)], timeout=300)
    assert not errors, errors
    assert set(results) == set(ALL_ALGORITHMS)
    print(f"\n[métrica] 10 usuarios concurrentes, 10 algoritmos, 2 workers: {time.time() - t0:.1f}s")


def test_prediction_flood_during_training_does_not_starve_the_jobs(system):
    """Las predicciones se calculan DENTRO del actor de la DB (hilo único): una avalancha no debe hacer que los workers
    pierdan el lease de sus jobs, que siguen siendo los mismos que sin avalancha."""
    owner = new_client(system, "a")
    ds = owner.upload_dataset("iris_names.csv", iris_names())
    first = owner.submit_job(ds["dataset_id"], model_def(owner, "sgd_logistic"), SHORT, client_request_id="flood-model")
    model_id = owner.wait_job(first["job_id"], timeout=120)["model_id"]
    jobs = [owner.submit_job(ds["dataset_id"], model_def(owner, "softmax_regression"), {"batch_size": 10, "epochs": 8, "seed": s},
                             client_request_id=f"flood-{s}") for s in range(2)]
    stop, latencies, failures = threading.Event(), [], []

    def predictor():
        c = new_client(system, "a")
        try:
            while not stop.is_set():
                t = time.perf_counter()
                try:
                    c.predict(model_id, [5.0, 3.4, 1.5, 0.2])
                    latencies.append(time.perf_counter() - t)
                except Exception as exc:                # noqa: BLE001
                    failures.append(exc)
        finally:
            c.close()

    threads = [threading.Thread(target=predictor) for _ in range(8)]
    [t.start() for t in threads]
    try:
        done = [owner.wait_job(j["job_id"], timeout=240) for j in jobs]
    finally:
        stop.set()
        [t.join(30) for t in threads]
    latencies.sort()
    p95 = latencies[int(len(latencies) * 0.95)] if latencies else None
    print(f"\n[métrica] {len(latencies)} predicciones durante el entrenamiento, p95={p95 and p95 * 1000:.0f} ms, fallos={len(failures)}")
    assert not failures, failures[:3]
    assert [d["estado"] for d in done] == ["COMPLETADO", "COMPLETADO"]
    assert all(d["lost_count"] == 0 for d in done), "los workers perdieron el lease durante la avalancha"
    owner.close()


def test_a_submit_retry_storm_over_http_creates_exactly_one_job(system):
    c = new_client(system, "b")
    ds = c.upload_dataset("iris_names.csv", iris_names())
    ids = []

    def retry():
        cc = new_client(system, "b")
        try:
            ids.append(cc.submit_job(ds["dataset_id"], model_def(cc), SHORT, client_request_id="tormenta")["job_id"])
        finally:
            cc.close()

    errors = run_in_threads([retry] * 40, timeout=120)
    assert not errors, errors[:3]
    assert len(set(ids)) == 1 and len(c.jobs()) == 1
    c.wait_job(ids[0], timeout=120)
    assert len(c.trained_models()) == 1
    c.close()


def test_a_concurrent_upload_storm_of_identical_datasets_stores_one(system):
    c = new_client(system, "c")
    ids = []

    def upload(i):
        cc = new_client(system, "c")
        try:
            ids.append(cc.upload_dataset(f"copia{i}.csv", iris_names(), client_request_id=f"up-{i}")["dataset_id"])
        finally:
            cc.close()

    errors = run_in_threads([lambda i=i: upload(i) for i in range(30)], timeout=120)
    assert not errors, errors[:3]
    assert len(set(ids)) == 1 and len(c.datasets()) == 1, "30 subidas simultáneas del mismo contenido deben dar un solo dataset"
    c.close()


# ---------------------------------------------------------------------------- cola y cancelaciones
def test_cancelling_a_burst_of_long_jobs_frees_the_workers(system):
    clients = [new_client(system, x) for x in "123"]
    try:
        long_jobs = []
        for c in clients:
            ds = c.upload_dataset("iris_names.csv", iris_names())
            for s in range(3):
                long_jobs.append((c, c.submit_job(ds["dataset_id"], model_def(c, "softmax_regression"),
                                                  {"batch_size": 1, "epochs": 1000, "seed": s}, client_request_id=f"burst-{s}")))
        time.sleep(2)
        errors = run_in_threads([lambda c=c, j=j: c.cancel(j["job_id"], client_request_id=f"cancel-{j['job_id'][:8]}") for c, j in long_jobs], timeout=60)
        assert not errors, errors[:3]
        for c, j in long_jobs:
            assert c.wait_job(j["job_id"], timeout=60)["estado"] == "CANCELADO"
        probe = clients[0]
        ds = probe.upload_dataset("iris_names.csv", iris_names())
        t0 = time.time()
        small = probe.submit_job(ds["dataset_id"], model_def(probe), SHORT, client_request_id="tras-cancelar")
        assert probe.wait_job(small["job_id"], timeout=90)["estado"] == "COMPLETADO"
        print(f"\n[métrica] con 9 jobs largos cancelados, el siguiente job tardó {time.time() - t0:.1f}s")
    finally:
        [c.close() for c in clients]


def test_a_user_with_many_long_jobs_delays_everyone_else_fifo(system):
    """Caracteriza la planificación actual: es FIFO sin cuotas por usuario. Un usuario que encola 6 jobs largos retrasa
    el job corto de otro hasta que los workers quedan libres (no hay equidad entre clientes)."""
    hog, other = new_client(system, "d"), new_client(system, "e")
    try:
        ds = hog.upload_dataset("iris_names.csv", iris_names())
        hogs = [hog.submit_job(ds["dataset_id"], model_def(hog, "softmax_regression"), {"batch_size": 1, "epochs": 1000, "seed": s},
                               client_request_id=f"hog-{s}") for s in range(6)]
        ds2 = other.upload_dataset("iris_names.csv", iris_names())
        small = other.submit_job(ds2["dataset_id"], model_def(other), SHORT, client_request_id="pequeno")
        time.sleep(5)
        assert other.job(small["job_id"])["estado"] == "PENDIENTE", "si esto cambia, el planificador ya reparte con equidad"
        for j in hogs:
            hog.cancel(j["job_id"], client_request_id=f"c-{j['job_id'][:8]}")
        assert other.wait_job(small["job_id"], timeout=90)["estado"] == "COMPLETADO"
    finally:
        hog.close()
        other.close()


# ---------------------------------------------------------------------------- recursos
def test_knn_final_evaluation_is_quadratic_but_does_not_lose_the_lease(system):
    """La evaluación final de kNN compara cada fila con todas las guardadas (O(n²)). Con 30 000 filas tarda ~10 s, más que
    el lease del cluster de pruebas (2 s): el LeaseKeeper tiene que seguir renovando durante el cálculo."""
    c = new_client(system, "f")
    try:
        data = make_csv(30_000, 10, seed=11)
        ds = c.upload_dataset("grande.csv", data)
        t0 = time.time()
        job = c.submit_job(ds["dataset_id"], model_def(c, "knn_classifier"), {"batch_size": 10_000})
        done = c.wait_job(job["job_id"], timeout=280)
        print(f"\n[métrica] kNN 30 000 filas (3 batches): {time.time() - t0:.1f}s, lost={done['lost_count']}")
        assert done["estado"] == "COMPLETADO" and done["lost_count"] == 0 and len(done["attempts"]) == 1
        (model,) = c.trained_models()
        assert c.predict(model["model_id"], [0.0] * 10)["version_id"] == model["canonical_version_id"]
    finally:
        c.close()


def test_a_dataset_at_the_size_limit_trains_with_a_light_model(system):
    c = new_client(system, "0")
    try:
        per_row = len(make_csv(1000, 10)) / 1000
        data = make_csv(int(4_900_000 / per_row), 10)
        assert len(data) <= 5 * 1024 * 1024
        t0 = time.time()
        ds = c.upload_dataset("maximo.csv", data)
        job = c.submit_job(ds["dataset_id"], model_def(c, "nearest_centroid"), {"batch_size": 5000})
        assert c.wait_job(job["job_id"], timeout=200)["estado"] == "COMPLETADO"
        print(f"\n[métrica] dataset de {len(data) / 1e6:.2f} MB (filas {ds['n_rows']}): subida+entrenamiento {time.time() - t0:.1f}s")
    finally:
        c.close()


# ---------------------------------------------------------------------------- averías encadenadas
def test_chained_failures_worker_db_worker_db_give_the_same_model(system):
    c = new_client(system, "7")
    try:
        ds = c.upload_dataset("iris_names.csv", iris_names())
        md = model_def(c, "softmax_regression")
        hp = {"batch_size": 10, "epochs": 12, "seed": 5}                                  # 180 batches, determinista
        control = c.submit_job(ds["dataset_id"], md, hp, client_request_id="ctl")
        control_done = c.wait_job(control["job_id"], timeout=200)
        assert control_done["estado"] == "COMPLETADO"

        job = c.submit_job(ds["dataset_id"], md, hp, client_request_id="cadena")
        assert wait_batches(c, job["job_id"], 20)["estado"] == "EN_EJECUCION", "terminó antes de la avería"
        for w in system["workers"]:
            system["ray"].kill(w, no_restart=False)                                       # 1) workers
        wait_batches(c, job["job_id"], 50)
        kill_and_wait_back(system)                                                        # 2) DB
        wait_batches(c, job["job_id"], 90)
        for w in system["workers"]:
            system["ray"].kill(w, no_restart=False)                                       # 3) workers otra vez
        wait_batches(c, job["job_id"], 130)
        kill_and_wait_back(system)                                                        # 4) DB otra vez
        done = c.wait_job(job["job_id"], timeout=280)
        assert done["estado"] == "COMPLETADO" and done["last_confirmed_batch"] == 180, done["estado"]
        assert c.metrics(job["job_id"])["final"] == c.metrics(control["job_id"])["final"]
        print(f"\n[métrica] 4 averías encadenadas: {len(done['attempts'])} attempts, lost={done['lost_count']}, errores={done['attempts_count']}")
    finally:
        c.close()
