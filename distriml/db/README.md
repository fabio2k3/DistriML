# Módulo `db`

El nodo de base de datos. Mantiene el registro de entradas (WAL), deriva de él todas las tablas, se sincroniza con las
demás DBs, elige coordinador y asigna trabajos a los workers. Puede importar `common`, `discovery`, `storage` y `api`
(lo vigila `tests/test_architecture.py`); **nunca importa `worker` ni `client`**. Se empaqueta en `docker/db.Dockerfile`.

## Ideas que lo organizan todo

1. **El WAL es un conjunto de entradas inmutables.** Una entrada confirmada nunca se modifica ni se borra, y no hay
   rollback.
2. **El estado es una función pura del conjunto** (`Resolve(E)`): no depende del orden de llegada. Es lo que permite
   fusionar tras una partición sin deshacer nada. **`state.py` se escribe así desde el primer día**, aunque al
   principio haya una sola DB; si se escribe como una secuencia de actualizaciones habrá que rehacerlo.
3. **`200 OK` = la entrada está escrita con `fsync` en `quorum(|R0|)` DBs**, donde `R0` es el conjunto de alcanzables
   del coordinador en el momento de admitir la entrada. Un 503 `no_confirm` **no** significa que la entrada no exista.
4. **Todo lo que depende del tiempo o de la red recibe un reloj y un transporte inyectables.** Ninguna clase de este
   paquete llama directamente a `time.monotonic()`, `time.sleep()` ni `httpx`. En producción se usa el reloj real y
   HTTP; en las pruebas, uno falso, para que las elecciones y las particiones se prueben en milisegundos.
5. **`reachable` es local a cada DB.** Dos DBs pueden verlo distinto; el sistema no intenta detectar particiones.

Parámetros (en `common/config.py`): `T_sync` 2 s, `T_fail` 6 s, `T_confirm` 4 s, `T_lease` 10 s, `ε` 1 s, `T_stable`
10 s, `T_gap` 20 s, `max_attempts` 5.

## Qué va en cada archivo

| Archivo | Contiene | Tarea | Estado |
|---|---|---|---|
| `quorum.py` | `quorum(n) = n // 2 + 1` | — | **hecho** |
| `vclock.py` | Relojes vectoriales: `merge`, `leq`, `happened_before`, `concurrent`, `weight`, `tie_key` | — | **hecho** |
| `scheduler.py` | Reglas puras de asignación: leases, retroceso, presupuestos de reintentos | — | **hecho** (viene del prototipo) |
| `wal.py` | `WALEntry` y `WALStore`: formato de una entrada y almacenamiento en disco | DB-1 | **hecho** |
| `state.py` | `DerivedState`: tablas derivadas del conjunto de entradas | DB-2 | **hecho** |
| `merge.py` | Reglas de reconciliación por dominio | DB-3 | **hecho** |
| `sync.py` | `EntrySet` (hash de conjunto) y `SyncLoop` (ronda de sincronización) | DB-4 | por hacer |
| `write_path.py` | `WritePath`: admisión, `R0`, `WALAppend`, confirmación por mayoría | DB-5 | **parcial**: una sola DB (Hito 1); falta `R0` y mayoría (Hito 2) |
| `membership.py` | `Reachability`: alcanzabilidad local y estados `FAILED` / `CATCHING_UP` | DB-6 | por hacer |
| `lease.py` | `LeaseHolder` y `LeasePromises` | DB-7 | por hacer |
| `election.py` | `Election`: quién es el coordinador, relevo y gracia | DB-8 | por hacer |
| `read_path.py` | `ReadPath`: lecturas locales y lecturas consistentes | DB-9 | por hacer |
| `assignment.py` | `Assigner`: registro de workers, jobs, leases, checkpoints, `reap` | DB-10 | **hecho** (Hito 1) |
| `node.py` | `DBNode`: ensambla todas las piezas y ofrece `DBService` completo | DB-13 | **hecho** |
| `peer_api.py` | `create_db_app`: rutas HTTP (cliente, worker, artefactos, `/peer/*`) | DB-14 | **hecho** |
| `main.py` | Punto de entrada: `python -m distriml.db.main` | DB-14 | **hecho** |
| `peer_protocol.py` | Mensajes entre DBs (`Digest`, `Summary`, `PushPull`, `WALAppend`, `LeaseRequest`, `VoteRequest`) | — | definidos |
| `artifact_replication.py` | `ArtifactReplicator`: replicar un artefacto a la mayoría de `R0` | WD-9 | por hacer |
| `inference.py` | `InferenceService`: inferencia sobre modelos propios y estadísticas | WD-10 | por hacer |

`artifact_replication.py` e `inference.py` están en este paquete porque corren dentro del nodo DB, pero sus tareas
llevan el prefijo `WD` porque pertenecen al grupo de tareas de workers, descubrimiento y artefactos (ver
`docs/PLAN.md`). Se conectan con el resto solo a través de los contratos de la sección 4 del plan.

Piezas fuera de este paquete que se usan: `common/transport.py` (WD-1), `common/bootstrap.py` (WD-8),
`discovery/` (WD-3, WD-4) y `storage/artifact_router.py` (WD-7).

## Qué hay que hacer en cada archivo

### `wal.py` (DB-1)

- Fichero `wal.csv` de solo anexado: `leader_id, incarnation, counter, term, vc (JSON), op, payload (JSON), crc32`.
- `append` hace `fsync` **antes** de devolver; la entrada solo se confirma a quien la espera después.
- Al arrancar (`load`) se verifica el `crc32` de cada fila. Una **última fila truncada se descarta** (ninguna entrada
  confirmada puede estar en ese estado). Una fila inválida **en medio** del fichero se trata como disco perdido: nueva
  `incarnation` y entrada como `JOINING`.
- `max_counter(leader_id, incarnation)` permite al coordinador reanudar su contador tras reiniciar.
- Casos: fichero inexistente (nodo nuevo), fila truncada al final, fila corrupta en medio, entrada duplicada
  (`append` idempotente por `entry_id`).

### `state.py` (DB-2)

- `apply(entry)` une la entrada al conjunto, recalcula **solo las claves afectadas** (job, dataset, modelo o nodo) y
  devuelve esas claves. Es idempotente.
- Una entrada cuya clave está incompleta (por ejemplo, un `BATCH_CONFIRMED` que llega antes que su `JOB_ASSIGNED`)
  se guarda y espera; al llegar lo que falta, el resultado es el mismo que en el orden inverso.
- Las vistas (`job`, `jobs`, `model`, `models`, `dataset`, `datasets`, `membership`, `pending_jobs`) devuelven las
  mismas formas que la API del cliente (`common/interfaces.py`).
- Prueba clave: **aplicar las mismas entradas en cualquier orden da el mismo estado** (propiedad con órdenes
  aleatorias).

### `merge.py` (DB-3)

Reglas puras; `state.py` las llama.

- `winning_attempt`: gana el attempt con más progreso en su cadena, luego el no revocado, luego el peso del último
  batch y, por último, el menor `attempt_id`. **Nunca se mezclan cadenas de checkpoints.**
- `chain_progress`: longitud de la cadena de batches confirmados de un attempt.
- `merge_membership`: máximo monótono por `(node_id, incarnation)`: `JOINING < ACTIVE < LEAVING < REMOVED`.
- `resolve_model_versions`: si dos versiones de un modelo chocan, la perdedora se renombra y se marca `ORPHANED`.
- Estado terminal de un job: el máximo de `CANCELADO < FALLIDO < COMPLETADO`.
- Los topes de reintentos (`max_attempts`, `max_lost`, `max_unstarted`) se calculan como función del conjunto de
  entradas, nunca con contadores mutables.

### `sync.py` (DB-4)

- `EntrySet`: `root_hash` = suma módulo 2^256 de `SHA-256(entry_id)`; se actualiza en O(1) al añadir una entrada y no
  depende del orden. `summary()` devuelve el watermark por `(leader_id, incarnation)` y solo los huecos.
  `missing_for(otro_summary)` calcula lo que le falta al otro lado.
- `SyncLoop.round()`, cada `T_sync`: `Digest` → si el hash coincide, `Ack` (casi cero bytes); si no, `Need` →
  `Summary` en ambos sentidos → `PushPull` por lotes ordenados por `(leader_id, incarnation, counter)`.
- Cada `10 × T_sync` se fuerza el intercambio de `Summary` aunque los hashes coincidan.
- Un hueco que dura más de `T_gap` y cuya `incarnation` ya no puede reaparecer lo cierra el coordinador con
  `GAP_CLOSED`.
- Un nodo en `JOINING` recibe el WAL completo (esta versión no compacta).

### `write_path.py` (DB-5)

Flujo descrito en la cabecera del archivo. Lo esencial:

- Idempotencia por `(client_id, client_request_id)`: misma petición devuelve el mismo resultado; mismo id con
  contenido distinto, 409.
- Sin coordinador, 503 `no_ca`. Si el coordinador es otra DB, el reenvío es interno: el cliente nunca recibe
  redirecciones.
- El coordinador fija `R0`, asigna `entry_id`, `vc` y `term`, escribe con `fsync` y manda `WALAppend` a `R0`.
- Cada nodo de `R0` rechaza si tiene una promesa a otro coordinador.
- Con `quorum(|R0|)` confirmaciones y lease vigente: 200. Si no llegan en `T_confirm`: 503 `no_confirm`.
- Con `|R0| = 1` basta la copia local (una sola DB funciona).

### `membership.py` (DB-6)

- `reachable(D) = {D} ∪ { j : j es ACTIVE en el WAL, visto hace ≤ T_fail, no está CATCHING_UP, y su incarnation
  observada coincide con la de la membership }`.
- Estados persistentes (van al WAL): `JOINING → ACTIVE → LEAVING → REMOVED`. Derivados (no se escriben):
  `FAILED`, `CATCHING_UP`.
- Un nodo que vuelve tras `FAILED` pasa a `CATCHING_UP` y solo cuenta de nuevo cuando su digest cubre el
  `committed_watermark` que esta DB tenía al recibir su primer digest tras el regreso.
- Recibe el reloj por parámetro (`clock`).

### `lease.py` y `election.py` (DB-7 y DB-8)

- El coordinador es la DB alcanzable de menor `node_id` que tiene un lease con `quorum(reachable)` ACKs.
- `LeaseHolder.renew` cada `T_lease / 3`: se anota el instante de envío, y con la mayoría de ACKs
  `lease_until = t_envío + T_lease − ε`; si no, `step_down`.
- `LeasePromises`: quien acepta **promete** no conceder lease ni aceptar `WALAppend` de otro coordinador durante
  `T_lease`, medido con su propio reloj.
- `term` para fencing; `T_stable` como histéresis para no cambiar de coordinador por parpadeos; relevo ordenado
  (handoff); y `T_lease` de gracia a los attempts en curso tras un cambio de coordinador.
- No hay relojes sincronizados: los plazos viajan como duraciones y solo se asume una deriva acotada (`ε`).

### `read_path.py` (DB-9)

- `local(fn)` (por defecto): cualquier DB responde desde su estado derivado local; consistencia eventual.
- `consistent(fn)`: se resuelve en el coordinador (una DB que no lo es hace proxy). El coordinador responde solo tras
  verificar que su lease sigue vigente, o confirmando con la mayoría de `reachable` que sigue siéndolo: un coordinador
  aislado que aún no sabe que perdió el lease **no** responde como actualizado. No es linealizable globalmente.

### `assignment.py` (DB-10)

- Porta del prototipo la lógica de `scheduler.py` y cada operación de `DBService`: `register_worker`, `request_job`,
  `renew_lease`, `upload_checkpoint`, `complete_job`, `report_failure`, `report_unavailable` y `reap`.
- Solo el coordinador asigna: así dos workers no trabajan en el mismo job a la vez (salvo particiones, límite
  declarado).
- Antes de confirmar una entrada que referencia un artefacto llama a
  `ArtifactReplicator.ensure_replicated(sha256, r0, timeout_s)`.
- Cinco motivos de revocación, con su tope cada uno (`common/constants.py`): `WORKER_ERROR` → `max_attempts`;
  `WORKER_LOST` → `max_lost`; `NEVER_STARTED` y `ARTIFACT_UNAVAILABLE` → `max_unstarted`; `CANCEL` → ninguno.

### `node.py`, `peer_api.py`, `main.py` (DB-13 y DB-14)

- `DBNode` crea e interconecta WAL, estado, sync, membership, lease, election, write path, read path, asignación,
  replicación e inferencia, y expone `DBService`. Recibe `Config` y `Discovery`.
- `create_db_app(node)` monta las rutas (cliente, worker, `NODE_HELLO`, artefactos con
  `storage.artifact_router`, y las `PEER_*` de `common/routes.py`).
- `main.py` solo ensambla con `common/bootstrap.py`: identidad, `Discovery`, `DBNode`, `serve`, parada con SIGTERM.

### `artifact_replication.py` (WD-9) e `inference.py` (WD-10)

- `ensure_replicated(sha256, r0, timeout_s)` devuelve `True` si el artefacto está en `quorum(|R0|)` nodos de `R0`
  antes de `timeout_s`; si falta en alguno, lo recupera de otro que lo tenga o el coordinador responde `RETRY` al
  worker. Quien lo llama le pasa `R0`; no lo calcula. `fetch_missing` trae de otra DB alcanzable un artefacto que
  falta (así lo reciben las demás DBs por sync). Si se pierden todas las copias de un checkpoint, el coordinador
  retrocede `next_batch` al último cuyo artefacto sigue disponible.
- `InferenceService`: cualquier DB atiende `predict` desde su estado derivado local y su almacén de artefactos (si no
  tiene el artefacto, lo reclama a otra DB). Las estadísticas son un contador por nodo fuera del WAL, con clave
  `(model_id, version, minute, node_id, incarnation)`; `stats_delta` / `merge_stats` las fusionan con el máximo por
  clave y viajan en el `Digest`; `model_stats` suma por `(node_id, incarnation)`. Lee el estado a través de las vistas
  de `DerivedState` (necesita DB-2).

## Casos que hay que cubrir (y probar)

| Caso | Comportamiento esperado |
|---|---|
| Una sola DB, un worker | Se confirma con la copia local; es el comportamiento del prototipo. |
| Escritura con 3 DBs | 200 con 2 copias; con la tercera caída sigue funcionando. |
| Se pierde la mayoría de `R0` | 503 `no_confirm`; la entrada sigue viva y converge luego por sync. |
| Mismo `client_request_id` dos veces | El mismo resultado; con contenido distinto, 409. |
| Entradas llegan desordenadas | El estado derivado es el mismo. |
| Una DB cae y vuelve **con el disco intacto** (`docker stop` / `start`) | `FAILED` → `CATCHING_UP` → `ACTIVE`; se pone al día por sync; mismo hash raíz. |
| Una DB vuelve **con el disco vacío** (`docker rm` y su volumen) | Nueva `incarnation`, `JOINING`, recibe el WAL completo; sus entradas perdidas se cierran con `GAP_CLOSED`. |
| Cae el coordinador en pleno entrenamiento | Otra DB asume tras el vencimiento del lease; el attempt tiene gracia; el job termina con el mismo modelo. |
| Partición con los dos lados entrenando el mismo job | Al reunirse gana un solo attempt, no se mezclan cadenas, ningún modelo entrenado se pierde. |
| Fila truncada al final del WAL | Se descarta al arrancar. |
| Fila corrupta en medio del WAL | Se trata como disco perdido. |

## Orden de trabajo y pruebas

Orden por dependencias: `wal` → `state` → `write_path` → `assignment` → `node` / `peer_api` / `main` (Hito 1);
`sync` → `membership` (Hito 2); `lease` → `election` → `read_path` (Hito 3); `merge` y `GAP_CLOSED` (Hito 4). Detalle
en `docs/PLAN.md`.

Cada clase se prueba aislada con reloj y transporte falsos; las pruebas de varios nodos juntos se hacen en
memoria (varios `DBNode` unidos por un transporte falso con particiones) antes de pasar a contenedores.
