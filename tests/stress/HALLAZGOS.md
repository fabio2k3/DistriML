# Hallazgos de las pruebas de estrés

Todo lo de esta lista se midió en un entorno Linux de 1 máquina (Python 3.13, Ray 2.60, 2 workers) sobre la versión
con los modelos nuevos del catálogo. Cada punto indica el test que lo demuestra. Las cifras son de esa máquina:
sirven para el orden de magnitud, no como valores garantizados.

## Fallos reales (el sistema se comporta mal con entradas que él mismo permite)

| # | Hallazgo | Evidencia |
|---|---|---|
| B1 | **ARREGLADO** · `linear_regression_gd` con `l2=1e6` y entre ~31 y ~61 pasos deja los pesos finitos pero `mse`/`r2` en `inf`. El job queda **COMPLETADO** y desde ese momento `GET /models` y `GET /jobs/<id>/metrics` de ese usuario devuelven **500** (el JSON no admite `inf`). El usuario pierde el listado de todos sus modelos. | `test_no_number_of_steps_leaves_infinite_metrics_in_a_completed_job` (ahora pasa; el job falla con mensaje claro y no deja modelo) |
| B2 | La detección de divergencia solo salta con pesos no finitos: `lr=1000` da `r2 ≈ -1e29` y el job se da por bueno. | `test_a_diverged_linear_model_is_not_reported_as_a_success` |
| B3 | **ARREGLADO** · Un job cuyo artefacto no se puede leer (`ARTIFACT_UNAVAILABLE`) o cuyo worker muere antes de renovar el lease (`NEVER_STARTED`) **no consume ningún presupuesto**: se reasigna indefinidamente y nunca llega a FALLIDO. | `test_a_job_that_can_never_start_ends_failed_after_max_unstarted` (tope nuevo `max_unstarted`=50, variable `DISTRIML_MAX_UNSTARTED`) |
| B4 | Etiquetas de texto en un modelo de **regresión** se aceptan y se entrenan como índices alfabéticos 0..k-1, sin aviso. | `test_text_labels_on_a_regression_model_are_a_clean_400` |

## Límites de diseño (funcionan, pero cuestan o no escalan)

| # | Hallazgo | Medido |
|---|---|---|
| D1 | **kNN guarda todos los puntos en cada checkpoint**, así que el disco crece con (nº de batches × nº de filas). Dataset de 2 MB con batch 20: **884 MB** (×456 el dataset). Con el máximo de 5 MB (≈56 000 filas) y batch 20 la estimación (extrapolada, no medida) es de varios GB. Cualquier usuario puede llenar el disco del cluster. | 0,49 MB / batch 50 → 22,8 MB; 1,9 MB / batch 100 → 179 MB; 1,9 MB / batch 20 → 884 MB. Un modelo incremental (`nearest_centroid`, `least_squares`, `sgd_*`) queda en ×1–2 |
| D2 | **No hay recolección de checkpoints**: tras completar un job se conservan todos para siempre (un blob por batch), de cualquier algoritmo. Borrar una versión tampoco borra sus blobs. | `test_every_checkpoint_stays_in_the_store_after_completion` |
| D3 | La evaluación final de kNN es O(n²): 10 000 filas 1,1 s, 20 000 4,6 s, 40 000 21,7 s. Con 30 000 filas el job entero tardó ~20 s y el lease aguantó (el `LeaseKeeper` renueva en otro hilo), sin pérdidas. | `test_knn_final_evaluation_is_quadratic_but_does_not_lose_the_lease` |
| D4 | La caché de modelos de inferencia se acota por **número** (32), no por bytes, y las predicciones se calculan dentro del actor de la DB (hilo único). 32 modelos kNN grandes en caché = memoria de la DB sin tope. | `test_model_cache_is_bounded_in_bytes` |
| D5 | Planificación **FIFO sin equidad entre usuarios**: un usuario con 6 jobs largos deja a otro con un job corto en PENDIENTE hasta que se cancelan. | `test_a_user_with_many_long_jobs_delays_everyone_else_fifo` |
| D6 | Las averías de infraestructura **gastan el presupuesto del job**: con 4 averías encadenadas (2 de workers, 2 de DB) el job acabó con `lost=4` y backoff de 32 s. Si cada avería sigue sumando 1 pérdida (extrapolación, no probado), `max_lost=20` averías de infraestructura dejarían un job FALLIDO sin culpa suya. | `test_chained_failures_worker_db_worker_db_give_the_same_model` |
| D7 | Un dataset de una sola clase se acepta con `sgd_logistic` (comprobado) y falla dentro del entrenamiento, gastando `max_attempts` intentos; debería ser un 400 al crear el job. | `test_a_data_error_is_detected_at_submit_time_not_after_five_attempts` |
| D8 | El usuario no ve **por qué** falló un job: solo `FALLIDO` y `revoke_reason=WORKER_ERROR`; el mensaje se queda en el log del worker. | `test_a_failed_job_tells_the_user_why` |
| D9 | Ray muestra al matar workers el aviso «actor … has constructor arguments in the object store and max_restarts > 0 … the actor restart will fail» (ray#53727). En estas pruebas los reinicios funcionaron, pero depende de Ray. | salida de los tests con averías |

## Lo que aguantó (con test que lo protege)

- 10 usuarios simultáneos con los 10 algoritmos sobre 2 workers: todos COMPLETADO, aislados, 4 s en total.
- 1332 predicciones en paralelo (8 hilos) durante dos entrenamientos: 0 errores, p95 = 26 ms, sin pérdida de lease.
- 40 `submit` simultáneos con el mismo `client_request_id` → un solo job; 30 subidas simultáneas del mismo contenido → un solo dataset.
- 9 jobs largos cancelados a la vez: los workers quedan libres y el siguiente job tarda 0,5 s.
- Dataset de 4,89 MB (56 229 filas) con `nearest_centroid`: 1,7 s.
- 4 averías encadenadas (workers, DB, workers, DB) con un modelo determinista: mismas métricas finales que sin averías.
- Los 6 modelos nuevos reanudan igual desde **cada** checkpoint posible; NaN/inf, 1 fila, etiquetas NaN y entradas de predicción hostiles dan 400 limpio en los 10 algoritmos.
- 200 clientes servidos por orden de llegada; 1000 jobs de un cliente paginan sin pérdidas ni repetidos; reinicio con 1500 jobs en pocos segundos; contadores de inferencia compactados al reiniciar.

## No probado

Cluster con varias máquinas, discos lentos o llenos, Windows nativo, datasets reales de más de 5 MB (el sistema los rechaza),
cientos de workers, ni cortes de red entre procesos (solo se matan procesos).
