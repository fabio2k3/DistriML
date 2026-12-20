# Plan de implementación

Reparto acordado: **Persona A** hace el núcleo de la base de datos (registro de entradas, sincronización, merge, quórum, coordinación) y la asignación de trabajos. **Persona B** hace los workers, el descubrimiento de nodos (común a todos los tipos de nodo), los artefactos con su replicación, la inferencia y los contenedores. Las pruebas de fallos y de estrés las hacen los dos juntos (sección 2).

Los identificadores `DB-n` (tareas de la base de datos, Persona A) y `WD-n` (tareas de workers y descubrimiento, Persona B) son los de los `TODO(...)` del código. El plan está ordenado por hitos, no por fechas. Cada módulo tiene su guía de trabajo: `distriml/discovery/README.md`, `distriml/db/README.md` y `distriml/worker/README.md` (qué va en cada archivo, qué hay que hacer y qué casos cubrir).

## 1. Reparto

| | Persona A | Persona B |
|---|---|---|
| **Responsabilidad** | Registro de entradas (WAL), estado derivado, sincronización, merge, membresía, coordinador, caminos de lectura y escritura, reenvío al coordinador, asignación de trabajos, nodo DB y su aplicación HTTP | Descubrimiento de nodos, proceso worker, cliente de la DB desde el worker (con cambio de DB), transporte, artefactos (rutas y replicación a la mayoría), inferencia y estadísticas, contenedores, adaptación de la consola |
| **Módulos** | `db/wal.py`, `state.py`, `merge.py`, `vclock.py`, `quorum.py`, `membership.py`, `lease.py`, `election.py`, `write_path.py`, `read_path.py`, `sync.py`, `assignment.py`, `peer_protocol.py`, `peer_api.py`, `node.py`, `main.py`, `docker/db.Dockerfile` | `discovery/*`, `worker/remote_db.py`, `worker/main.py`, `storage/*`, `common/transport.py`, `common/bootstrap.py`, `db/artifact_replication.py`, `db/inference.py`, `docker/worker.Dockerfile`, `docker/client.Dockerfile` |
| **Ya hecho y reutilizable** | `scheduler.py` (reglas puras), `interfaces.py`, `api/app.py`, lógica del prototipo para portar | `worker.py`, `trainer.py`, `ArtifactStore`, `FakeDB` para probar sin DB real, lógica de inferencia del prototipo |

`db/artifact_replication.py` y `db/inference.py` están en el paquete `db` porque corren dentro del nodo DB, pero los escribe Persona B.

## 2. Pruebas compartidas

Las pruebas de fallos y de estrés son responsabilidad de los dos; ninguna persona es dueña del banco de pruebas.

- **Reparto por escenarios, no por dueño del módulo.** Cada uno escribe escenarios que rompen código que no escribió. Por ejemplo, uno hace «matar el coordinador en pleno entrenamiento» y el otro «partición con los dos lados entrenando el mismo job».
- **Una sola suite de estrés** y un único informe de hallazgos, con la convención del prototipo.
- **Revisión cruzada de lo más delicado.** Persona A revisa la replicación de artefactos y la inferencia (dependen de `R0` y del estado derivado); Persona B revisa el camino de escritura y la asignación (el invariante de un solo attempt vigente por job se apoya en el coordinador y en la confirmación por mayoría).
- **Reloj y transporte inyectables en todo** (ver sección 4), para que cualquiera pueda escribir escenarios deterministas sin conocer el interior del otro.

## 3. Modularidad y contenedores

Cada tipo de nodo (cliente, DB y worker) corre como un proceso independiente en su propia imagen, así que el código se organiza para poder empaquetarse por separado:

| Paquete | Puede importar | Imagen que lo incluye |
|---|---|---|
| `common` | solo `common` | todas |
| `discovery`, `storage`, `api` | `common` | worker (`discovery`), DB (los tres) |
| `worker` | `common`, `discovery` | worker |
| `client` | `common` | cliente |
| `db` | `common`, `discovery`, `storage`, `api` | DB |

- **Un punto de entrada por imagen**: `python -m distriml.db.main`, `python -m distriml.worker.main` y `python -m distriml.client`. Lo que comparten los dos procesos de nodo (identidad, servidor, parada con SIGTERM) está en `common/bootstrap.py`.
- **Una lista de librerías por imagen** en `requirements/` (el cliente solo necesita `httpx`; la DB y el worker comparten versiones de numpy y scikit-learn porque los checkpoints son pickles).
- **Una prueba que lo vigila**: `tests/test_architecture.py` falla si un paquete importa otro que no le corresponde o si una imagen arrastraría una librería que no instala. Se comprobó insertando una violación a propósito.
- **Toda la configuración por variables de entorno `DISTRIML_*`**, sin ficheros que haya que montar. El nombre DNS de las DBs es el alias de red que comparten los contenedores de DB.
- Los comandos para levantar la red están en `docs/DOCKER.md`. Los Dockerfiles y esos comandos **no se han probado** todavía (no había demonio de Docker donde se escribieron).

Reglas para no romper la modularidad: un módulo nuevo se coloca en el paquete del nodo que lo usa; si lo necesitan dos tipos de nodo, va a `common` (y entonces no puede importar nada de otro paquete); una librería nueva se añade al `requirements` de la imagen que la necesita y a la prueba de arquitectura.

## 4. Contratos entre las dos partes

Son lo primero que se congela (Hito 0). Se cambian solo de común acuerdo.

1. **`common/interfaces.py` (`DBService`)**: las operaciones de worker (`register_worker`, `request_job`, `renew_lease`, `upload_checkpoint`, `complete_job`, `report_failure`, `report_unavailable`, `put_artifact`, `get_artifact`). `worker.py` y `trainer.py` solo conocen esta interfaz; por eso el worker no cambia al dejar de usar el prototipo.
2. **`common/routes.py`**: las rutas HTTP y sus cuerpos. B las llama desde `RemoteDB`; A las sirve desde la aplicación de la DB, y las de artefactos las monta con el router que B escribe.
3. **API de `Discovery`** (`discovery/discovery.py`): `peers`, `address_of`, `any_db`, `mark_unreachable`, `on_peer_found`, `handle_hello`. A la usa para saber a quién mandar sus resúmenes y para dar de alta nodos nuevos; B la usa para elegir DB.
4. **`ArtifactStore`** (`common/artifacts.py`, ya hecho): `put`, `get`, `has`, `list_hashes`.
5. **Replicación de artefactos** (`db/artifact_replication.py`): A llama a `ensure_replicated(sha256, r0, timeout_s)` desde la asignación antes de confirmar una entrada que referencia un artefacto, y B la implementa. A le pasa `R0` y el conjunto de nodos alcanzables; B no calcula ninguno de los dos.
6. **Inferencia** (`db/inference.py`): B implementa `predict`, `stats_delta`, `merge_stats` y `model_stats`; A le da lectura de `DerivedState` (modelo, versiones, propietario) y llama a `stats_delta` / `merge_stats` desde la ronda de sync.

7. **Cambios en `routes.py` y `messages.py`**: tras el Hito 0 no deberían cambiar. Si hace falta, lo propone quien lo necesita, lo acepta la otra persona antes de escribir código que dependa del cambio, y se aplica en un commit aparte con el cambio descrito.
8. **Transporte y direcciones** (decidido): HTTP con JSON entre todos los nodos; el `node_id` se configura explícitamente en cada nodo con `DISTRIML_NODE_ID` (es único y ordenable, y el menor `node_id` alcanzable es el coordinador). La `incarnation` no se configura: la genera el nodo cuando arranca con el disco vacío.
9. **Motivos de revocación** (decidido, ver sección 7): se conservan los cinco del prototipo, definidos en `common/constants.py`: `WORKER_ERROR`, `WORKER_LOST`, `NEVER_STARTED`, `CANCEL` y `ARTIFACT_UNAVAILABLE`, con los topes que ya implementa `db/scheduler.py`.

Regla para ambos: **todo lo que dependa del tiempo o de la red recibe un reloj y un transporte inyectables**. Así las rondas de sync, las elecciones y los merges se prueban en milisegundos y de forma determinista, sin hilos ni contenedores.

## 5. Hitos

### Hito 0: contratos congelados

Los dos, en conjunto, antes de escribir lógica.

- Revisar `messages.py`, `routes.py`, `interfaces.py` y `config.py`.
- Comprobar que el código refleja las decisiones de la sección 7 (todas tomadas).

**Hecho cuando**: ninguno de los dos necesita del otro para seguir trabajando en el siguiente hito.

### Hito 1: una DB, un worker, de extremo a extremo

| Persona A | Persona B |
|---|---|
| DB-1 `WALStore` (escritura con `fsync`, `crc32`, arranque que descarta la última fila truncada) | WD-1 transporte HTTP |
| DB-2 `DerivedState`: **escribir ya el estado como función pura del conjunto de entradas**, aunque haya una sola DB (así no hay que rehacerlo en el Hito 4) | WD-2 fuentes de direcciones (DNS, semillas) e `IpCache` |
| DB-5 camino de escritura con un solo nodo (confirma con su copia local) | WD-3 y WD-4 `Discovery` completo con un solo tipo de respuesta |
| DB-10 `Assigner`, portando del prototipo las reglas de leases, retroceso y presupuestos de reintentos | WD-5 `RemoteDB` |
| DB-13 y DB-14 `DBNode`, aplicación HTTP y arranque | WD-6 proceso worker |
| | WD-7 rutas de artefactos |
| | WD-10 inferencia y estadísticas (sobre las vistas de `DerivedState` que expone A) |

**Hecho cuando**: con una DB y dos workers se completa un job desde la consola; matar un worker no pierde el trabajo; reiniciar la DB recupera todo del WAL. Es el mismo comportamiento que ya tiene el prototipo, sobre la arquitectura nueva.

B construye las tres imágenes en este hito (WD-8: `common/bootstrap.py` y Dockerfiles) y comprueba que cada nodo arranca en su contenedor.

### Hito 2: varias DBs sin fallos de coordinador

| Persona A | Persona B |
|---|---|
| DB-4 sincronización: resumen con hash de conjunto, intercambio de lo que falta, vigilancia de huecos | `Discovery` usado también entre DBs; alta de nodos nuevos |
| DB-6 membresía y alcanzabilidad (`FAILED`, `CATCHING_UP`, `JOINING`) | `RemoteDB` cambia de DB cuando una deja de responder |
| DB-5 escritura con varias DBs (`R0`, confirmación por mayoría) | WD-9 replicación de artefactos a la mayoría de `R0` |

**Hecho cuando**: con tres contenedores de DB una escritura se confirma con dos copias; se mata una DB (`docker stop`, disco intacto) y el sistema sigue; al volver pasa por `CATCHING_UP`, se pone al día y las tres terminan con el mismo hash raíz.

### Hito 3: coordinador

| Persona A | Persona B |
|---|---|
| DB-7 lease y promesas | El worker se vuelve a registrar al cambiar el coordinador |
| DB-8 elección (menor id), relevo ordenado y gracia a los attempts en curso | Prueba con el worker de matar el coordinador en pleno entrenamiento |
| Reenvío interno al coordinador desde cualquier DB y lecturas contra el coordinador (DB-9) | |

**Hecho cuando**: se mata el coordinador durante un entrenamiento, otra DB asume, y el job termina con el mismo modelo que sin fallo.

### Hito 4: particiones y merge

| Persona A | Persona B |
|---|---|
| DB-3 reglas de merge: attempt ganador, máximo monótono de estados, renombrado de versiones en conflicto | Scripts de partición de red entre grupos de nodos (con A, ver sección 2) |
| Regreso con el disco vacío: `JOINING`, nueva `incarnation` y `GAP_CLOSED` (obligatorio, decisión 4) | Escenarios de convergencia, matando nodos con y sin su volumen (`docs/DOCKER.md`) |
| | Fusión de estadísticas de inferencia en el sync (WD-10) |

**Hecho cuando**: tras una partición en la que los dos lados entrenan el mismo job, al reunirse queda un único ganador, no se mezclan cadenas de checkpoints y no se pierde ningún modelo entrenado; y una DB que vuelve con el disco borrado entra como `JOINING`, recibe el registro completo, sus entradas perdidas se cierran con `GAP_CLOSED` y termina con el mismo hash raíz que las demás.

### Hito 5: verificación y entrega

- Pruebas de estrés sobre el sistema nativo, hechas por los dos (se reutiliza la suite de estrés del prototipo).
- README con los comandos de arranque de los nodos.
- Documento de límites declarados, actualizado con lo que se haya medido.

## 6. Dependencias

```
DB-1 WAL ─► DB-2 estado derivado ─► DB-5 escritura ─► DB-10 asignación ─► DB-13/DB-14 nodo
                  │                     │
                  │                     └─► DB-4 sync ─► DB-6 membresía ─► DB-7 lease ─► DB-8 elección
                  └─► DB-3 merge (se escribe al final pero DB-2 ya debe tener su forma)
```

B no depende de A hasta el Hito 1 de integración: puede avanzar contra `FakeDB` (para el worker) y contra direcciones falsas (para el descubrimiento). Dos piezas de B sí dependen de A: la inferencia necesita las vistas de `DerivedState` (DB-2) y la replicación de artefactos necesita `R0` (DB-5); hasta entonces B las prueba con un estado y un `R0` simulados.

## 7. Decisiones tomadas

1. **Transporte entre nodos**: HTTP con JSON, igual que la API del cliente.
2. **`node_id`**: configuración explícita en cada nodo (`DISTRIML_NODE_ID`); si falta, el nodo no arranca.
3. **Motivos de revocación**: se conservan los del prototipo (`WORKER_ERROR`, `WORKER_LOST`, `NEVER_STARTED`, `CANCEL`, `ARTIFACT_UNAVAILABLE`), cada uno con su tope. Un fallo de infraestructura (un worker que cae) no gasta el presupuesto de errores del algoritmo, y el tope sigue calculándose como función del conjunto de entradas, así que no afecta al merge. **Queda por hacer**: actualizar el documento de diseño largo, que habla de un único motivo `WORKER_FAILED`. El documento para el profesor no menciona los motivos y no cambia.
4. **Caídas de nodos**: se soportan los dos casos. Con el disco intacto el nodo conserva su registro y su `incarnation` y solo se pone al día (`CATCHING_UP`, Hito 2). Con el disco vacío es un nodo nuevo: `JOINING`, nueva `incarnation` y cierre de huecos con `GAP_CLOSED` (Hito 4).
5. **Cambios en la parte compartida** (`routes.py`, `messages.py`): pasan a ser una regla de contratos (sección 4, punto 7), no una decisión pendiente.

## 8. Riesgos

- **El estado derivado debe ser independiente del orden desde el principio.** Si en el Hito 1 se escribe como una secuencia de actualizaciones, el merge del Hito 4 obliga a rehacerlo.
- **El tiempo y la red.** Si el reloj o el transporte no son inyectables, las pruebas de elección y de partición serán lentas e inestables.
- **Los picos de trabajo no coinciden.** B concentra mucho en el Hito 1 (workers, descubrimiento, artefactos, inferencia, imágenes) y A en los Hitos 2 a 4 (sync, membresía, lease, elección, merge). Si B termina antes, puede adelantar escenarios de prueba para los Hitos 3 y 4.
- **La frontera de la asignación con el estado derivado.** La asignación (A) depende de qué attempt gana y de cómo se deriva el siguiente batch; si cambia esa semántica, cambia la asignación. Por eso las dos piezas son de A.
- **Mantener el trabajo duplicado como consecuencia aceptada**: durante una partición puede haber dos coordinadores y dos workers con el mismo job. Es una limitación declarada, no un fallo.
