# Módulo `worker`

El nodo worker: pide jobs a una DB, los entrena por batches y devuelve checkpoints. Solo puede importar `common` y
`discovery` (lo vigila `tests/test_architecture.py`); **nunca importa `db`**. Se empaqueta en `docker/worker.Dockerfile`.

## Qué va en cada archivo

| Archivo | Contiene | Tarea | Estado |
|---|---|---|---|
| `worker.py` | `Worker`: registro, bucle de petición de jobs, renovación de lease, parada | — | **hecho** (viene del prototipo) |
| `trainer.py` | `run_attempt`: descarga, entrenamiento por batches, checkpoints, cierre y errores | — | **hecho** (viene del prototipo) |
| `remote_db.py` | `RemoteDB`: implementa `DBService` sobre HTTP, con cambio de DB | WD-5 | por hacer |
| `main.py` | Punto de entrada del proceso: `python -m distriml.worker.main` | WD-6 | por hacer |

`worker.py` y `trainer.py` solo conocen la interfaz `DBService` (`common/interfaces.py`) y se prueban con
`tests/helpers/FakeDB`; por eso no cambian al pasar a la arquitectura nueva. Los identificadores `WK-n` que aparecen
en los comentarios de `trainer.py` son los del prototipo y describen fases del entrenamiento: no son tareas
pendientes.

Piezas de otros módulos que se necesitan:

- `common/transport.py`: `PeerClient` (WD-1), el cliente HTTP.
- `common/bootstrap.py`: `load_identity`, `serve`, `run_until_signal` (WD-8).
- `common/routes.py`: rutas `WORKER_*` y `ARTIFACT` (**ya definidas**).
- `discovery/`: `Discovery.any_db()` y `mark_unreachable()` (WD-4).

## Qué hay que hacer en cada archivo

### `remote_db.py` (WD-5)

Cada método de `DBService` es una llamada HTTP con JSON a la DB elegida. Correspondencia con las rutas:

| Método | Ruta |
|---|---|
| `register_worker` | `WORKER_REGISTER` |
| `request_job` | `WORKER_REQUEST_JOB` |
| `renew_lease` | `WORKER_RENEW` |
| `upload_checkpoint` | `WORKER_CHECKPOINT` |
| `complete_job` | `WORKER_COMPLETE` |
| `report_failure` | `WORKER_FAILURE` |
| `report_unavailable` | `WORKER_UNAVAILABLE` |
| `put_artifact` / `get_artifact` | `ARTIFACT` (`PUT` / `GET`) |

Reglas:

- Se elige una DB con `Discovery.any_db()` y se mantiene mientras responda.
- Un `TransportError` (la DB no responde): `mark_unreachable`, se prueba otra DB y se repite la llamada.
- Si no queda ninguna: `ContractError(503, "no_ca")`. `Worker._main_loop` ya sabe esperar y volver a registrarse.
- Un `ContractError` que devuelve la DB (400/404/409/503) **no se traduce ni se reintenta**: se propaga igual para
  que `worker.py` y `trainer.py` actúen como hoy. Hay que reconstruirlo con `status`, `reason` y `message` del cuerpo
  `{"error": ...}`.
- El worker nunca recibe redirecciones: la DB que lo atiende reenvía al coordinador.
- `get_artifact` y `put_artifact` prueban varias DBs antes de rendirse (un artefacto puede estar solo en algunas).
- Toda llamada se registra en el logger `distriml.proxy`.
- Recibe `Config`, `Discovery` y `PeerClient` por el constructor; el transporte es inyectable para las pruebas.

### `main.py` (WD-6)

Orden de arranque: configuración (`load_config`), logging, `load_identity`, `Discovery` (más su ruta `/node/hello`),
`PeerClient`, `RemoteDB`, `Worker`. Se detiene con SIGTERM llamando a `Worker.stop()`, que aborta el attempt en curso
para que otro worker lo retome desde el último checkpoint confirmado. No hay un número fijo de workers: arrancar otro
proceso añade uno y detenerlo lo retira.

## Casos que hay que cubrir (y probar)

| Caso | Comportamiento esperado |
|---|---|
| La DB elegida se cae a mitad de un entrenamiento | `RemoteDB` cambia de DB; el attempt sigue si el lease se renueva a tiempo. |
| Ninguna DB responde | `no_ca`; el worker espera y se vuelve a registrar. |
| La DB responde 503 `no_ca` | Se propaga tal cual (esa DB no ve coordinador). Puede haber otra DB con coordinador: el worker prueba otra antes de esperar. |
| Cambia el coordinador | La DB reenvía; el worker no lo nota salvo por la latencia. Si el lease se pierde, `worker.py` lo gestiona. |
| `get_artifact` no encuentra el binario en una DB | Se prueba en otra; si ninguna lo tiene, `ArtifactUnavailable` (lo maneja `trainer.py`). |
| SIGTERM durante un entrenamiento | `Worker.stop()` y salida limpia. |
| Un contenedor de worker se reinicia | El attempt anterior se revoca por lease vencido (`WORKER_LOST`) y otro worker lo retoma desde el último checkpoint. |

## Cómo se prueba

- `RemoteDB`: contra un servidor FastAPI de prueba en memoria, o con un transporte falso que simula caídas.
- `main.py`: arranque y parada con SIGTERM contra una DB falsa.
- Integración: dos workers contra la DB real a partir del Hito 1 (ver `docs/PLAN.md`).
