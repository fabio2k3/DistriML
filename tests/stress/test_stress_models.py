"""Estrés de datos, hiperparámetros y modelos, SIN Ray: DB real en proceso + el entrenador de referencia.

Se pregunta tres cosas, para los 10 algoritmos del catálogo:
  1. ¿Aguanta datos hostiles (columna constante, una sola clase, duplicados, texto, 50 clases, muchas columnas)?
     Resultado aceptable: rechazo limpio (400) o modelo entrenado con métricas finitas. Nunca un fallo interno.
  2. ¿Qué pasa con hiperparámetros en los bordes y con entradas de predicción hostiles?
  3. ¿Cuánto disco y cuánto tiempo cuesta entrenar? (kNN guarda todos los puntos en cada checkpoint.)

Las debilidades confirmadas están como `xfail(strict=True)`: la suite pasa en verde, y si alguien las corrige el test
avisa (XPASS) para que se quite la marca.
"""
import math
import time

import pytest

from distriml.common import algorithms, catalog
from distriml.common.errors import ContractError
from distriml.common.ids import sha256_hex
from distriml.worker import trainer
from tests.helpers.db_utils import CLIENT_A, FakeClock, model_def_id, train
from tests.helpers.db_utils import make_db as _make_db
from tests.stress.support import (ALL_ALGORITHMS, CLASSIFIERS, NEW_ALGORITHMS, dir_bytes, make_csv, make_csv_for,
                                  rows_csv, task_of)

pytestmark = pytest.mark.stress


def make_db(path, **cfg):
    """DB con reloj manual (`db._test_clock`): `run_job` lo avanza para saltarse el backoff entre intentos."""
    clock = FakeClock()
    db = _make_db(path, clock=clock, **cfg)
    db._test_clock = clock
    return db


def upload(db, data: bytes, rid="ds"):
    return db.create_dataset(CLIENT_A, rid, "x.csv", sha256_hex(data), len(data), data)


def run_job(db, algorithm, data, hp=None, rid="j"):
    """Sube el dataset, crea el job y lo ejecuta con el worker REAL (`run_attempt`) hasta que termine.
    Devuelve (assignment del primer attempt, modelo listado o None). Si el job falla, `db.last_attempts` dice cuántos
    attempts gastó."""
    from distriml.common.config import load_config
    ds = upload(db, data, rid=f"ds-{rid}")
    db.create_job(CLIENT_A, rid, ds["dataset_id"], model_def_id(algorithm), {"batch_size": 10, **(hp or {})})
    cfg = load_config(data_dir=db.cfg.data_dir, log_level="CRITICAL")
    first, attempts = None, 0
    for _ in range(30):
        a = db.request_job("w1")
        if a is None:
            clock = getattr(db, "_test_clock", None)
            if clock is None:
                break
            clock.advance(120_000)                    # salta el backoff entre intentos
            continue
        first = first or a
        attempts += 1
        trainer.run_attempt(a, "w1", db, cfg)
        if job_of(db)["estado"] in ("COMPLETADO", "FALLIDO", "CANCELADO"):
            break
    db.last_attempts = attempts
    models = db.list_models(CLIENT_A)
    return first, (models[0] if models else None)


def job_of(db):
    (job,) = db.list_jobs(CLIENT_A)
    return db.get_job(CLIENT_A, job["job_id"])


# ---------------------------------------------------------------------------- 1. datos hostiles
HOSTILE = {
    "columna_constante": rows_csv([f"5,{i},{i % 2}" for i in range(40)]),
    "una_sola_clase": rows_csv([f"{i},{i * 2},1" for i in range(40)]),
    "puntos_duplicados": rows_csv([f"1,1,{i % 2}" for i in range(40)]),
    "una_muestra_por_clase": rows_csv([f"{i},{i * 2},{i}" for i in range(40)]),
    "dos_filas": rows_csv(["1,2,0", "3,4,1"]),
    "una_columna_de_features": rows_csv([f"{i},{i % 2}" for i in range(40)], header="a,label"),
    "valores_enormes": rows_csv([f"{i * 1e150},{i},{i % 2}" for i in range(40)]),
    "valores_minusculos": rows_csv([f"{i * 1e-150},{i * 1e-160},{i % 2}" for i in range(40)]),
}


@pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
@pytest.mark.parametrize("case", sorted(HOSTILE))
def test_hostile_dataset_is_rejected_cleanly_or_trained_with_finite_metrics(tmp_path, algorithm, case):
    db = make_db(tmp_path)
    try:
        _, model = run_job(db, algorithm, HOSTILE[case])
    except ContractError as exc:
        assert exc.status == 400, f"rechazo con código {exc.status} ({exc.reason}); debería ser 400"
        return
    job = job_of(db)
    if job["estado"] == "FALLIDO":                       # fallo limpio del job, sin modelo y atribuido al entrenamiento
        assert model is None and any(a["revoke_reason"] == "WORKER_ERROR" for a in job["attempts"]), job
        return
    assert model is not None, f"el job quedó {job['estado']} sin modelo"
    values = [v for v in model["metrics"].values() if isinstance(v, float)]
    assert values and all(math.isfinite(v) for v in values), model["metrics"]


ONE_CLASS = rows_csv([f"{i},{i * 2},1" for i in range(40)])


def test_a_data_error_in_training_fails_the_job_after_the_attempt_budget(tmp_path):
    """sgd_logistic con una sola clase: sklearn lanza ValueError en cada intento. El job debe terminar FALLIDO
    (no quedarse colgado), gastando como mucho max_attempts intentos."""
    db = make_db(tmp_path)
    run_job(db, "sgd_logistic", ONE_CLASS)
    job = job_of(db)
    assert job["estado"] == "FALLIDO"
    assert db.last_attempts <= db.cfg.max_attempts


@pytest.mark.xfail(strict=True, reason="DEBILIDAD: un dataset de una sola clase se acepta y el job gasta max_attempts intentos antes de fallar; debería ser un 400 al crearlo")
def test_a_data_error_is_detected_at_submit_time_not_after_five_attempts(tmp_path):
    db = make_db(tmp_path)
    ds = upload(db, ONE_CLASS)
    with pytest.raises(ContractError) as exc:
        db.create_job(CLIENT_A, "j", ds["dataset_id"], model_def_id("sgd_logistic"), {"batch_size": 10})
    assert exc.value.status == 400


@pytest.mark.xfail(strict=True, reason="DEBILIDAD de observabilidad: el motivo del fallo (mensaje del worker) no llega al usuario; solo ve FALLIDO/WORKER_ERROR")
def test_a_failed_job_tells_the_user_why(tmp_path):
    db = make_db(tmp_path)
    run_job(db, "sgd_logistic", ONE_CLASS)
    view = job_of(db)
    assert view["estado"] == "FALLIDO"
    assert any(k in view for k in ("error", "last_error", "failure", "motivo"))


@pytest.mark.xfail(strict=True, reason="DEBILIDAD: las etiquetas de texto se aceptan en modelos de regresión y se entrenan como índices alfabéticos 0..k-1 (resultado sin sentido, sin aviso)")
@pytest.mark.parametrize("algorithm", [a for a in ALL_ALGORITHMS if task_of(a) == "regression"])
def test_text_labels_on_a_regression_model_are_a_clean_400(tmp_path, algorithm):
    data = rows_csv([f"{i},{i * 2},{'si' if i % 2 else 'no'}" for i in range(40)])
    db = make_db(tmp_path)
    with pytest.raises(ContractError) as exc:
        run_job(db, algorithm, data)
    assert exc.value.status == 400


@pytest.mark.parametrize("algorithm", CLASSIFIERS)
def test_fifty_classes_train_and_fifty_one_are_rejected(tmp_path, algorithm):
    db = make_db(tmp_path)
    _, model = run_job(db, algorithm, make_csv(600, 6, classes=50, seed=3), {"batch_size": 100})
    assert model is not None
    too_many = rows_csv([f"{i},{i * 2},clase{i % 51:02d}" for i in range(600)])      # 51 etiquetas de texto
    with pytest.raises(ContractError) as exc:
        upload(db, too_many, rid="ds-51-text")
    assert (exc.value.status, exc.value.reason) == (400, "invalid_dataset")
    ds = upload(db, make_csv(600, 6, classes=51, seed=3), rid="ds-51-int")           # 51 enteras: se sube, pero no es clasificable
    with pytest.raises(ContractError) as exc:
        db.create_job(CLIENT_A, "j51", ds["dataset_id"], model_def_id(algorithm), {"batch_size": 100})
    assert (exc.value.status, exc.value.reason) == (400, "dataset_incompatible")


@pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
def test_wide_dataset_400_features_trains_in_reasonable_time(tmp_path, algorithm):
    db = make_db(tmp_path)
    t0 = time.perf_counter()
    _, model = run_job(db, algorithm, make_csv_for(algorithm, 300, d=400, seed=5), {"batch_size": 100})
    assert model is not None
    assert time.perf_counter() - t0 < 60


def test_dataset_size_limit_is_exact_at_the_boundary(tmp_path):
    """Un CSV justo por debajo del máximo se acepta; el primero que lo supera se rechaza con 400 dataset_too_large."""
    db = make_db(tmp_path)
    limit = db.cfg.max_dataset_bytes
    n = 1000
    while len(make_csv(n, 10)) < limit * 0.9:
        n += 3000
    under = make_csv(n, 10)
    assert len(under) < limit
    t0 = time.perf_counter()
    assert upload(db, under, rid="under")["n_rows"] == n
    assert time.perf_counter() - t0 < 15, "analizar un dataset del tamaño máximo tarda demasiado"
    over = make_csv(int(n * 1.2), 10)
    assert len(over) > limit
    with pytest.raises(ContractError) as exc:
        upload(db, over, rid="over")
    assert (exc.value.status, exc.value.reason) == (400, "dataset_too_large")


# ---------------------------------------------------------------------------- 2. hiperparámetros y predicción
def create(db, algorithm, hp, rid="j"):
    data = make_csv_for(algorithm, 60)
    ds = upload(db, data, rid=f"ds-{rid}")
    return db.create_job(CLIENT_A, rid, ds["dataset_id"], model_def_id(algorithm), hp)


@pytest.mark.parametrize("algorithm,hp", [
    ("knn_classifier", {"k": 0}), ("knn_classifier", {"k": 1001}), ("knn_regressor", {"k": -3}),
    ("least_squares", {"alpha": -1.0}), ("least_squares", {"alpha": float("nan")}),
    ("softmax_regression", {"lr": 0}), ("softmax_regression", {"lr": -0.1}), ("softmax_regression", {"lr": float("inf")}),
    ("linear_regression_gd", {"lr": 1e4}), ("linear_regression_gd", {"l2": -1}), ("linear_regression_gd", {"epochs": 1001}),
    ("softmax_regression", {"batch_size": 0}), ("nearest_centroid", {"batch_size": 100_001}),
    ("knn_classifier", {"epochs": 5}), ("nearest_centroid", {"epochs": 2}), ("least_squares", {"epochs": 7}),
    ("knn_classifier", {"k": "5"}), ("knn_classifier", {"k": 5.5}), ("knn_classifier", {"k": True}),
    ("knn_classifier", {"inventado": 1}), ("softmax_regression", {"seed": 2 ** 32}),
])
def test_out_of_range_hyperparameters_are_a_clean_400(tmp_path, algorithm, hp):
    db = make_db(tmp_path)
    with pytest.raises(ContractError) as exc:
        create(db, algorithm, hp)
    assert exc.value.status == 400


@pytest.mark.parametrize("algorithm,hp", [
    ("knn_classifier", {"k": 1000}), ("knn_regressor", {"k": 1}), ("least_squares", {"alpha": 1e6}),
    ("softmax_regression", {"lr": 1e-9, "epochs": 1}), 
    ("nearest_centroid", {"batch_size": 100_000}), ("softmax_regression", {"batch_size": 1, "epochs": 2}),
    ("knn_classifier", {"seed": 0}), ("knn_classifier", {"seed": 2 ** 32 - 1}),
])
def test_boundary_hyperparameters_are_accepted_and_train(tmp_path, algorithm, hp):
    db = make_db(tmp_path)
    data = make_csv_for(algorithm, 60)
    ds = upload(db, data)
    db.create_job(CLIENT_A, "j", ds["dataset_id"], model_def_id(algorithm), hp)
    train(db, "w1", db.request_job("w1"))
    (model,) = db.list_models(CLIENT_A)
    assert all(math.isfinite(v) for v in model["metrics"].values() if isinstance(v, float))


@pytest.fixture(scope="module")
def trained_models(tmp_path_factory):
    """Un modelo entrenado por algoritmo (4 características), para probar la predicción hostil."""
    out = {}
    for algorithm in ALL_ALGORITHMS:
        db = make_db(tmp_path_factory.mktemp(algorithm))
        _, model = run_job(db, algorithm, make_csv_for(algorithm, 120, d=4, seed=1), {"batch_size": 40})
        out[algorithm] = (db, model["model_id"])
    return out


HOSTILE_INPUTS = {
    "vacio": [], "pocas": [1.0], "muchas": [0.0] * 5, "nan": [float("nan")] * 4, "inf": [float("inf")] * 4,
    "menos_inf": [float("-inf")] * 4, "texto": ["a"] * 4, "nulos": [None] * 4, "anidado": [[0.0] * 4],
}


@pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
@pytest.mark.parametrize("name", sorted(HOSTILE_INPUTS))
def test_hostile_predict_input_is_a_clean_400(trained_models, algorithm, name):
    db, model_id = trained_models[algorithm]
    with pytest.raises(ContractError) as exc:
        db.predict(CLIENT_A, model_id, {"features": HOSTILE_INPUTS[name]})
    assert (exc.value.status, exc.value.reason) == (400, "invalid_input")


@pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
@pytest.mark.parametrize("magnitude", [1e30, 1e150, 1e300])
def test_huge_but_finite_features_never_return_a_non_finite_prediction(trained_models, algorithm, magnitude):
    """Un NaN/inf en la respuesta rompería la serialización JSON del gateway (500). Debe ser número finito o un 400."""
    db, model_id = trained_models[algorithm]
    try:
        result = db.predict(CLIENT_A, model_id, {"features": [magnitude] * 4})
    except ContractError as exc:
        assert exc.status == 400
        return
    assert math.isfinite(float(result["prediction"])), result


# ---------------------------------------------------------------------------- 3. coste en disco y tiempo
def disk_used(tmp_path, algorithm, n, batch, **hp):
    db = make_db(tmp_path)
    data = make_csv_for(algorithm, n)
    run_job(db, algorithm, data, {"batch_size": batch, **hp})
    return len(data), dir_bytes(tmp_path)


def test_incremental_models_keep_checkpoints_close_to_the_dataset_size(tmp_path):
    for i, algorithm in enumerate(["sgd_logistic", "nearest_centroid", "least_squares", "softmax_regression"]):
        size, disk = disk_used(tmp_path / str(i), algorithm, 5000, 25, **({"epochs": 1} if algorithm in ("sgd_logistic", "softmax_regression") else {}))
        assert disk < 4 * size, f"{algorithm}: {disk / size:.1f}× el dataset"


def test_knn_disk_use_grows_with_the_number_of_batches(tmp_path):
    """Caracteriza el coste: cada checkpoint de kNN contiene TODOS los puntos vistos, así que el disco es
    ~cuadrático en el número de batches: partir en la mitad de batch el doble de batches ≈ el doble de disco."""
    size, coarse = disk_used(tmp_path / "a", "knn_classifier", 5000, 100)
    _, fine = disk_used(tmp_path / "b", "knn_classifier", 5000, 50)
    assert fine > 1.7 * coarse, (coarse, fine)
    assert fine > 20 * size                                  # ya con 5000 filas y 100 batches: decenas de veces el dataset


@pytest.mark.xfail(strict=True, reason="DEBILIDAD: el disco de kNN es O(batches × filas); un dataset de 2 MB con batch 20 ocupa ~0,9 GB")
def test_knn_disk_use_stays_bounded_relative_to_the_dataset(tmp_path):
    size, disk = disk_used(tmp_path, "knn_classifier", 5000, 50)
    assert disk < 10 * size


@pytest.mark.xfail(strict=True, reason="DEBILIDAD: no hay recolección de checkpoints; todos se conservan para siempre")
def test_intermediate_checkpoints_are_collected_after_the_job_completes(tmp_path):
    db = make_db(tmp_path)
    a, _ = run_job(db, "sgd_logistic", make_csv(500, 10), {"batch_size": 10, "epochs": 1})
    assert a.total_batches == 50
    assert len(db.store.list_hashes()) <= 5                  # dataset + modelo final (+ margen)


def test_every_checkpoint_stays_in_the_store_after_completion(tmp_path):
    """Documenta el estado actual: tras completar, el store guarda dataset + un blob por batch (sin repetidos)."""
    db = make_db(tmp_path)
    a, _ = run_job(db, "sgd_logistic", make_csv(500, 10), {"batch_size": 10, "epochs": 1})
    assert len(db.store.list_hashes()) >= a.total_batches


@pytest.mark.xfail(strict=True, reason="DEBILIDAD: la divergencia solo se detecta con pesos no finitos; lr=1000 da r2≈-1e29 y el job queda COMPLETADO")
def test_a_diverged_linear_model_is_not_reported_as_a_success(tmp_path):
    from distriml.common.config import load_config
    db = make_db(tmp_path)
    data = make_csv(200, 10, regression=True)
    ds = upload(db, data)
    db.create_job(CLIENT_A, "j", ds["dataset_id"], model_def_id("linear_regression_gd"),
                  {"batch_size": 200, "epochs": 5, "lr": 1000.0})
    a = db.request_job("w1")
    trainer.run_attempt(a, "w1", db, load_config(data_dir=tmp_path, log_level="CRITICAL"))
    models = db.list_models(CLIENT_A)
    assert not models or models[0]["metrics"]["r2"] > -1e6, models[0]["metrics"]


def test_a_non_finite_divergence_fails_the_job_instead_of_saving_nan(tmp_path):
    """lr enorme con muchas épocas hace que los pesos desborden a inf: debe fallar, no guardar un modelo de NaN."""
    from distriml.common.config import load_config
    db = make_db(tmp_path)
    ds = upload(db, make_csv(200, 10, regression=True))
    db.create_job(CLIENT_A, "j", ds["dataset_id"], model_def_id("linear_regression_gd"),
                  {"batch_size": 200, "epochs": 1000, "lr": 1000.0})
    a = db.request_job("w1")
    trainer.run_attempt(a, "w1", db, load_config(data_dir=tmp_path, log_level="CRITICAL"))
    job = job_of(db)
    assert job["estado"] != "COMPLETADO" or all(math.isfinite(v) for v in db.list_models(CLIENT_A)[0]["metrics"].values()
                                                 if isinstance(v, float))


# ---------------------------------------------------------------------------- 4. determinismo y reanudación bajo cortes repetidos
@pytest.mark.parametrize("algorithm", NEW_ALGORITHMS)
def test_resuming_from_every_possible_checkpoint_gives_the_same_model(tmp_path, algorithm):
    """Cortar tras CADA batch posible y reanudar desde el checkpoint guardado debe dar el mismo estado final."""
    db = make_db(tmp_path / "ref")
    data = make_csv_for(algorithm, 120, d=5, seed=9)
    hp = {"batch_size": 30, "seed": 7}
    a, ref = run_job(db, algorithm, data, hp)
    ref_metrics = ref["metrics"]
    total = a.total_batches
    for cut in range(1, total):
        db2 = make_db(tmp_path / f"cut{cut}")
        ds = upload(db2, data)
        db2.create_job(CLIENT_A, "j", ds["dataset_id"], model_def_id(algorithm), {"batch_size": 10, **hp})
        a1 = db2.request_job("w1")
        train(db2, "w1", a1, upto=cut, finish=False)          # se corta el entrenamiento aquí
        db2.report_failure("w1", a1.attempt_id, "corte simulado")
        a2 = db2.request_job("w2")
        assert a2 and a2.next_batch == cut + 1, (cut, a2 and a2.next_batch)
        train(db2, "w2", a2)
        (m2,) = db2.list_models(CLIENT_A)
        assert m2["metrics"] == ref_metrics, f"corte en {cut}"


def test_knn_prediction_is_deterministic_with_ties(tmp_path):
    """Con todos los puntos a la misma distancia, la predicción no puede variar entre ejecuciones."""
    data = rows_csv([f"1,1,{i % 3}" for i in range(60)])
    answers = set()
    for i in range(3):
        db = make_db(tmp_path / str(i))
        _, model = run_job(db, "knn_classifier", data, {"k": 4})
        answers.add(db.predict(CLIENT_A, model["model_id"], {"features": [1.0, 1.0]})["prediction"])
    assert len(answers) == 1


# ---------------------------------------------------------------------------- 5. valores extremos DENTRO del rango permitido
def extreme_cases():
    """(algoritmo, nombre, hiperparámetros): cada hiperparámetro decimal en su máximo permitido, uno por uno."""
    out = []
    for definition in catalog.CATALOG.values():
        for name, spec in definition.hyperparam_schema.items():
            if spec["type"] == "float" and name not in definition.fixed_hyperparams:
                out.append(pytest.param(definition.algorithm, name, spec["max"], id=f"{definition.algorithm}-{name}={spec['max']:g}"))
    return out


@pytest.mark.parametrize("algorithm,name,value", extreme_cases())
def test_extreme_allowed_hyperparameters_never_poison_the_user_listing(tmp_path, algorithm, name, value):
    """Cualquier combinación que el catálogo permita debe terminar con un modelo de métricas finitas o con el job FALLIDO.
    Si no, `GET /models` y `GET /jobs/<id>/metrics` devuelven 500 (inf/NaN no son JSON válido) para ese usuario."""
    from fastapi.testclient import TestClient
    from distriml.api.app import create_app
    db = make_db(tmp_path)
    run_job(db, algorithm, make_csv_for(algorithm, 80, d=5, seed=2), {"batch_size": 20, name: value})
    api = TestClient(create_app(db), raise_server_exceptions=False)
    headers = {"X-Client-Id": CLIENT_A}
    job = job_of(db)
    assert api.get("/jobs", headers=headers).status_code == 200
    assert api.get("/models", headers=headers).status_code == 200, f"{algorithm} {name}={value}: el listado de modelos devuelve 500"
    if job["estado"] == "COMPLETADO":
        assert api.get(f"/jobs/{job['job_id']}/metrics", headers=headers).status_code == 200


@pytest.mark.parametrize("algorithm", ["linear_regression_gd"])
def test_no_number_of_steps_leaves_infinite_metrics_in_a_completed_job(tmp_path, algorithm):
    from fastapi.testclient import TestClient
    from distriml.api.app import create_app
    headers = {"X-Client-Id": CLIENT_A}
    data = make_csv_for(algorithm, 60, d=5, seed=4)
    for epochs in range(1, 71):
        db = make_db(tmp_path / f"e{epochs}")
        run_job(db, algorithm, data, {"batch_size": 60, "epochs": epochs, "lr": 0.1, "l2": 1e6})   # 1 batch por época
        api = TestClient(create_app(db), raise_server_exceptions=False)
        status = api.get("/models", headers=headers).status_code
        assert job_of(db)["estado"] in ("COMPLETADO", "FALLIDO")
        assert status == 200, f"{algorithm}: con epochs={epochs} (job {job_of(db)['estado']}) GET /models -> {status}"


def test_a_job_with_non_finite_metrics_fails_with_a_clear_error_and_leaves_no_model(tmp_path):
    """El caso que antes dejaba el job COMPLETADO con mse=inf (l2=1e6, 60 filas, batch 32 → 60 pasos)."""
    from fastapi.testclient import TestClient
    from distriml.api.app import create_app
    db = make_db(tmp_path)
    run_job(db, "linear_regression_gd", make_csv_for("linear_regression_gd", 60), {"batch_size": 32, "l2": 1e6})
    job = job_of(db)
    assert job["estado"] == "FALLIDO" and db.list_models(CLIENT_A) == []
    api = TestClient(create_app(db), raise_server_exceptions=False)
    assert api.get("/models", headers={"X-Client-Id": CLIENT_A}).status_code == 200

