"""Estrés del módulo DB sin Ray: muchos clientes y jobs, tormentas de reintentos, reinicios con mucho histórico,
presupuestos de fallos y coste de la inferencia. Todo en proceso, con reloj manual cuando importa el tiempo.
"""
import threading
import time

import pytest

from distriml.common import catalog
from distriml.common.errors import ContractError
from distriml.common.ids import sha256_hex
from tests.helpers.db_utils import CLIENT_A, CLIENT_B, FakeClock, make_db, model_def_id, new_dataset, train
from tests.stress.support import dir_bytes, make_csv, make_csv_for

pytestmark = pytest.mark.stress


def client_id(i: int) -> str:
    return f"{i:064x}"


def small_job(db, client, rid, algorithm="sgd_logistic", n=60, seed=0, hp=None):
    data = make_csv_for(algorithm, n, d=4, seed=seed)
    ds = db.create_dataset(client, f"ds-{rid}", f"{rid}.csv", sha256_hex(data), len(data), data)
    schema = catalog.BY_ALGORITHM[algorithm].hyperparam_schema
    base = {"batch_size": 20, **({"epochs": 1} if "epochs" in schema else {})}
    return db.create_job(client, rid, ds["dataset_id"], model_def_id(algorithm), {**base, **(hp or {})})


# ---------------------------------------------------------------------------- muchos clientes
def test_two_hundred_clients_are_isolated_and_served_in_arrival_order(tmp_path):
    db = make_db(tmp_path)
    jobs = [small_job(db, client_id(i), "j", seed=i)["job_id"] for i in range(200)]
    assert len(set(jobs)) == 200
    served = []
    t0 = time.perf_counter()
    for i in range(200):
        a = db.request_job(f"w{i % 2}")
        assert a is not None
        served.append(a.job_id)
        train(db, f"w{i % 2}", a)
    assert served == jobs, "los jobs deben servirse por orden de llegada"
    assert db.request_job("w0") is None
    assert time.perf_counter() - t0 < 120
    for i in (0, 99, 199):
        mine = db.list_models(client_id(i))
        assert len(mine) == 1 and mine[0]["job_id"] == jobs[i]
        assert len(db.list_jobs(client_id(i))) == 1 and len(db.list_datasets(client_id(i))) == 1


def test_one_client_with_a_thousand_jobs_pages_without_loss_or_repeats(tmp_path):
    db = make_db(tmp_path)
    data = make_csv(40, 3)
    ds = db.create_dataset(CLIENT_A, "ds", "x.csv", sha256_hex(data), len(data), data)
    ids = {db.create_job(CLIENT_A, f"j{i}", ds["dataset_id"], model_def_id("nearest_centroid"), {"batch_size": 20})["job_id"]
           for i in range(1000)}
    assert len(ids) == 1000
    seen, cursor, pages = [], None, 0
    while True:
        page = db.list_jobs(CLIENT_A, limit=100, cursor=cursor)
        if not page:
            break
        seen += [j["job_id"] for j in page]
        cursor, pages = page[-1]["job_id"], pages + 1
        assert pages < 50
    assert len(seen) == 1000 and set(seen) == ids


# ---------------------------------------------------------------------------- tormenta de reintentos
def test_a_retry_storm_with_the_same_request_id_creates_one_of_each(tmp_path):
    db = make_db(tmp_path)
    data = make_csv(60, 4)
    first_ds = db.create_dataset(CLIENT_A, "ds", "x.csv", sha256_hex(data), len(data), data)
    first_job = db.create_job(CLIENT_A, "job", first_ds["dataset_id"], model_def_id("sgd_logistic"), {"batch_size": 20, "epochs": 1})
    for _ in range(2000):
        assert db.create_dataset(CLIENT_A, "ds", "x.csv", sha256_hex(data), len(data), data) == first_ds
        assert db.create_job(CLIENT_A, "job", first_ds["dataset_id"], model_def_id("sgd_logistic"), {"batch_size": 20, "epochs": 1}) == first_job
    assert len(db.list_datasets(CLIENT_A)) == 1 and len(db.list_jobs(CLIENT_A)) == 1


def test_concurrent_threads_hammering_the_same_requests_do_not_duplicate(tmp_path):
    db = make_db(tmp_path)
    data = make_csv(60, 4)
    errors, results = [], []

    def hammer(n):
        try:
            for r in range(40):
                ds = db.create_dataset(CLIENT_A, f"ds{r % 5}", f"x{r % 5}.csv", sha256_hex(data + bytes([r % 5])), len(data) + 1, data + bytes([r % 5]))
                results.append(ds["dataset_id"])
        except Exception as exc:                       # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=hammer, args=(i,)) for i in range(16)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    # los 5 ficheros distintos añaden un byte final: pueden no ser CSV válidos, pero la respuesta debe ser coherente
    assert all(isinstance(e, ContractError) for e in errors), errors
    assert len(db.list_datasets(CLIENT_A)) <= 5


def test_same_request_id_with_a_different_payload_is_always_a_409(tmp_path):
    db = make_db(tmp_path)
    a, b = make_csv(60, 4, seed=1), make_csv(60, 4, seed=2)
    db.create_dataset(CLIENT_A, "same", "a.csv", sha256_hex(a), len(a), a)
    for _ in range(50):
        with pytest.raises(ContractError) as exc:
            db.create_dataset(CLIENT_A, "same", "b.csv", sha256_hex(b), len(b), b)
        assert (exc.value.status, exc.value.reason) == (409, "request_id_reused")


# ---------------------------------------------------------------------------- reinicios con histórico
def test_restart_with_a_large_history_reloads_everything_quickly(tmp_path):
    db = make_db(tmp_path)
    data = make_csv(40, 3)
    ds = db.create_dataset(CLIENT_A, "ds", "x.csv", sha256_hex(data), len(data), data)
    for i in range(1500):
        db.create_job(client_id(i % 30), f"j{i}", db.create_dataset(client_id(i % 30), f"d{i}", "x.csv", sha256_hex(data), len(data), data)["dataset_id"],
                      model_def_id("nearest_centroid"), {"batch_size": 20})
    jobs_before = {c: len(db.list_jobs(client_id(c), limit=1000)) for c in range(30)}
    t0 = time.perf_counter()
    again = make_db(tmp_path)
    reload_s = time.perf_counter() - t0
    assert {c: len(again.list_jobs(client_id(c), limit=1000)) for c in range(30)} == jobs_before
    assert reload_s < 10, f"recargar 1500 jobs tarda {reload_s:.1f}s"
    assert again.create_job(CLIENT_A, "nuevo", ds["dataset_id"], model_def_id("nearest_centroid"), {"batch_size": 20})["entry_id"] > "db:0"


def test_entry_ids_keep_increasing_across_many_restarts(tmp_path):
    seen = []
    for r in range(15):
        db = make_db(tmp_path)
        data = make_csv(40, 3, seed=r)
        seen.append(int(db.create_dataset(CLIENT_A, f"d{r}", "x.csv", sha256_hex(data), len(data), data)["entry_id"].split(":")[1]))
    assert seen == sorted(set(seen)), seen


def test_inference_counters_are_compacted_on_restart(tmp_path):
    clock = FakeClock()
    db = make_db(tmp_path)
    a = small_job(db, CLIENT_A, "j", "nearest_centroid")
    train(db, "w1", db.request_job("w1"))
    model_id = db.list_models(CLIENT_A)[0]["model_id"]
    for _ in range(3000):
        db.predict(CLIENT_A, model_id, {"features": [0.0] * 4})
    path = next(tmp_path.rglob("inference_stats*"))
    rows_before = len(path.read_text().splitlines())
    again = make_db(tmp_path)
    rows_after = len(path.read_text().splitlines())
    assert rows_before >= 3000 and rows_after <= 3, (rows_before, rows_after)
    version = again.list_models(CLIENT_A)[0]["canonical_version_id"]
    assert again.get_model_stats(CLIENT_A, model_id, version)["total_calls"] == 3000


# ---------------------------------------------------------------------------- presupuestos de fallos encadenados
def test_a_job_whose_workers_keep_disappearing_after_starting_ends_failed(tmp_path):
    """Workers que renovan una vez y luego desaparecen (WORKER_LOST): el job debe acabar FALLIDO tras max_lost pérdidas."""
    clock = FakeClock()
    db = make_db(tmp_path, clock=clock)
    small_job(db, CLIENT_A, "j", hp={"batch_size": 20})
    lost = 0
    while lost < 100:
        a = db.request_job(f"w{lost}")
        if a is None:
            clock.advance(61_000)                       # supera el backoff máximo (60 s)
            a = db.request_job(f"w{lost}")
        if a is None:
            break
        lost += 1
        assert db.renew_lease(f"w{lost - 1}", a.attempt_id) is not None      # llegó a arrancar
        clock.advance(db.cfg.lease_duration_ms + db.cfg.epsilon_ms + 1)      # y desaparece: el lease vence
    job = db.list_jobs(CLIENT_A)[0]
    assert job["estado"] == "FALLIDO" and lost <= db.cfg.max_lost + 1, (job["estado"], lost)


@pytest.mark.parametrize("failure", ["never_started", "artifact_unavailable"])
def test_a_job_that_can_never_start_ends_failed_after_max_unstarted(tmp_path, failure):
    """Un artefacto perdido o un worker que muere nada más arrancar ya no reasigna el job para siempre."""
    clock = FakeClock()
    db = make_db(tmp_path, clock=clock)
    small_job(db, CLIENT_A, "j")
    tries = 0
    while tries < 10 * db.cfg.max_unstarted:
        a = db.request_job("w1")
        if a is None:
            break
        tries += 1
        if failure == "artifact_unavailable":
            db.report_unavailable("w1", a.attempt_id, a.dataset_sha256)
        else:
            clock.advance(db.cfg.lease_duration_ms + db.cfg.epsilon_ms + 1)
    view = db.get_job(CLIENT_A, db.list_jobs(CLIENT_A)[0]["job_id"])
    assert view["estado"] == "FALLIDO" and tries == db.cfg.max_unstarted
    assert (view["attempts_count"], view["lost_count"]) == (0, 0)


def test_the_unstarted_budget_survives_a_db_restart(tmp_path):
    clock = FakeClock()
    db = make_db(tmp_path, clock=clock, max_unstarted=6)
    small_job(db, CLIENT_A, "j")
    for _ in range(4):
        a = db.request_job("w1")
        db.report_unavailable("w1", a.attempt_id, a.dataset_sha256)
    db = make_db(tmp_path, clock=clock, max_unstarted=6)             # reinicio: el recuento sale de la tabla attempts
    for _ in range(2):
        a = db.request_job("w1")
        db.report_unavailable("w1", a.attempt_id, a.dataset_sha256)
    assert db.list_jobs(CLIENT_A)[0]["estado"] == "FALLIDO" and db.request_job("w1") is None


def test_a_started_attempt_that_works_is_not_affected_by_the_unstarted_budget(tmp_path):
    clock = FakeClock()
    db = make_db(tmp_path, clock=clock, max_unstarted=2)
    small_job(db, CLIENT_A, "j")
    a = db.request_job("w1")
    db.report_unavailable("w1", a.attempt_id, a.dataset_sha256)      # 1 de 2
    train(db, "w1", db.request_job("w1"))
    assert db.list_jobs(CLIENT_A)[0]["estado"] == "COMPLETADO"


def test_complete_job_rejects_non_finite_final_metrics(tmp_path):
    from tests.helpers.db_utils import put_blob
    db = make_db(tmp_path)
    small_job(db, CLIENT_A, "j")
    a = db.request_job("w1")
    train(db, "w1", a, finish=False)
    for bad in (float("inf"), float("nan"), float("-inf")):
        with pytest.raises(ContractError) as exc:
            db.complete_job("w1", a.attempt_id, put_blob(db, b"modelo"), {"r2": bad, "mse": 1.0, "n": 5})
        assert (exc.value.status, exc.value.reason) == (400, "invalid_metrics")
    assert db.list_models(CLIENT_A) == []


def test_backoff_never_exceeds_the_cap(tmp_path):
    clock = FakeClock()
    db = make_db(tmp_path, clock=clock)
    small_job(db, CLIENT_A, "j")
    for _ in range(db.cfg.max_lost - 1):
        a = None
        for _ in range(3):
            a = db.request_job("w1")
            if a:
                break
            clock.advance(61_000)
        assert a is not None, "tras 61 s de espera siempre debe haber trabajo (tope de backoff 60 s)"
        clock.advance(db.cfg.lease_duration_ms + db.cfg.epsilon_ms + 1)


# ---------------------------------------------------------------------------- inferencia
def test_prediction_throughput_with_one_fsync_per_call(tmp_path):
    db = make_db(tmp_path)
    small_job(db, CLIENT_A, "j", "sgd_logistic")
    train(db, "w1", db.request_job("w1"))
    model_id = db.list_models(CLIENT_A)[0]["model_id"]
    n, t0 = 1000, time.perf_counter()
    for _ in range(n):
        db.predict(CLIENT_A, model_id, {"features": [0.0] * 4})
    rate = n / (time.perf_counter() - t0)
    print(f"\n[métrica] predict sgd_logistic: {rate:.0f} predicciones/s")
    assert rate > 100, f"{rate:.0f} predicciones/s"


def test_model_cache_is_bounded_by_count_and_keeps_answers_correct(tmp_path):
    from distriml.db.inference import CACHE_SIZE
    db = make_db(tmp_path)
    models = []
    for i in range(CACHE_SIZE + 8):
        small_job(db, client_id(i), "j", "nearest_centroid", seed=i)
        train(db, "w1", db.request_job("w1"))
        models.append((client_id(i), db.list_models(client_id(i))[0]["model_id"]))
    first = {}
    for client, model_id in models:
        first[model_id] = db.predict(client, model_id, {"features": [0.1, 0.2, 0.3, 0.4]})["prediction"]
    assert len(db.inference._cache) <= CACHE_SIZE
    for client, model_id in models:                      # tras expulsar de la caché, las respuestas no cambian
        assert db.predict(client, model_id, {"features": [0.1, 0.2, 0.3, 0.4]})["prediction"] == first[model_id]


@pytest.mark.xfail(strict=True, reason="DEBILIDAD: la caché de modelos se acota por número (32), no por bytes; 32 modelos kNN grandes pueden ocupar GB en la DB")
def test_model_cache_is_bounded_in_bytes(tmp_path):
    from distriml.db import inference
    assert hasattr(inference, "CACHE_BYTES")


def test_deleting_versions_while_predicting_never_returns_a_deleted_model(tmp_path):
    db = make_db(tmp_path)
    small_job(db, CLIENT_A, "j", "nearest_centroid")
    train(db, "w1", db.request_job("w1"))
    model = db.list_models(CLIENT_A)[0]
    stop, bad = threading.Event(), []

    def predictor():
        while not stop.is_set():
            try:
                db.predict(CLIENT_A, model["model_id"], {"features": [0.0] * 4})
            except ContractError as exc:
                if exc.status != 404:
                    bad.append(exc)

    t = threading.Thread(target=predictor)
    t.start()
    time.sleep(0.2)
    db.delete_model_version(CLIENT_A, "del-1", model["model_id"], model["canonical_version_id"])
    time.sleep(0.2)
    stop.set()
    t.join(10)
    assert not bad, bad
    with pytest.raises(ContractError) as exc:
        db.predict(CLIENT_A, model["model_id"], {"features": [0.0] * 4})
    assert exc.value.status == 404


def test_disk_use_of_the_metadata_tables_stays_small_per_job(tmp_path):
    db = make_db(tmp_path)
    for i in range(300):
        small_job(db, CLIENT_A, f"j{i}", "nearest_centroid", n=40, seed=i)
    tables = sum(f.stat().st_size for f in tmp_path.rglob("*.csv"))
    assert tables / 300 < 10_000, f"{tables / 300:.0f} bytes de tablas por job"
