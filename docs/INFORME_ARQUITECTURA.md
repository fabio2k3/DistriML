# DistriML: informe de arquitectura sin Ray

**Proyecto:** P01, plataforma distribuida de entrenamiento y serving de modelos de machine learning.

**Autores:**

    Glenda Natali Rios Rodriguez C-412

    Fabio Víctor Alonso Bañobre C-411

**Entrega:** parte 2, informe de arquitectura

DistriML es una plataforma que entrena modelos de machine learning en varios nodos y los sirve para realizar predicciones. La primera fase se implementó sobre Ray, con una única base de datos. Este informe describe la arquitectura que la sustituye: un conjunto de bases de datos que replican un registro de hechos, un coordinador elegido entre ellas, workers que entrenan por batches y una consola. Todos los mecanismos distribuidos se implementan en el código del proyecto.

El requisito que determina el diseño es que el sistema continúe operando mientras quede **al menos una DB y un worker**. De él se derivan las demás decisiones: la consistencia es eventual, ningún umbral depende de un número fijo de nodos y los conflictos se resuelven con reglas deterministas.

El registro de decisiones, las dependencias y los límites están en [`DECISIONES.md`](DECISIONES.md).

**Contenido**

1. [Servicio y garantías](#1-servicio-y-garantías)
2. [Arquitectura sin Ray](#2-arquitectura-sin-ray)
3. [Perfil de los componentes](#3-perfil-de-los-componentes)
4. [Operación de extremo a extremo](#4-operación-de-extremo-a-extremo)
5. [Dos fallos y recuperación](#5-dos-fallos-y-recuperación)
6. [Estado de la implementación](#6-estado-de-la-implementación)

---

## 1. Servicio y garantías

### 1.1 Clientes y operaciones requeridas

El cliente es un usuario que interactúa con el sistema mediante una consola. Registra un dataset, selecciona un algoritmo de un catálogo fijo, solicita un entrenamiento, consulta su progreso y utiliza el modelo resultante. No requiere conocer el número de nodos ni cuál de ellos coordina.

| Necesidad | Operación | Resultado observable |
|---|---|---|
| Consultar el catálogo | `GET /model-definitions` | Lista de 10 algoritmos, igual en todas las DBs |
| Registrar un dataset | `POST /datasets` | `dataset_id` y metadatos (filas, columnas, clases), o `400` si el CSV no es válido |
| Consultar datasets | `GET /datasets`, `GET /datasets/{id}` | Solo los propios |
| Entrenar | `POST /jobs` | `job_id`, idéntico si la petición se repite |
| Consultar el progreso | `GET /jobs`, `GET /jobs/{id}`, `GET /jobs/{id}/metrics` | Estado, batch actual, worker de cada intento y métricas por batch |
| Cancelar | `POST /jobs/{id}/cancel` | Job `CANCELADO`, o `409` si ya había terminado |
| Consultar modelos | `GET /models`, `GET /models/{id}/versions` | Modelos propios y sus versiones |
| Borrar una versión | `DELETE /models/{id}/versions/{version_id}` | La versión deja de existir |
| Predecir | `POST /predict` | Predicción con un modelo propio |
| Consultar estadísticas | `GET /models/{id}/stats` | Número de predicciones y latencia media por minuto |

Las operaciones coinciden con las de la fase de Ray. Ninguna hace referencia a actores, objetos remotos ni nodos, por lo que el contrato se conserva y el cambio de arquitectura afecta únicamente a la implementación interna.

### 1.2 Garantías del sistema

| # | Garantía | Significado para el cliente |
|---|---|---|
| G1 | **Durabilidad de lo confirmado** | Una respuesta `200` implica que el hecho está escrito con `fsync` en la mayoría de las DBs que el coordinador veía al admitirlo |
| G2 | **Ausencia de confirmaciones provisionales** | Una escritura responde `200`, un `4xx` o `503`. Un `503` no implica que la operación no se aplicara, sino que el sistema no puede confirmarla todavía |
| G3 | **Idempotencia** | Reintentar con el mismo `client_request_id` no crea un segundo dataset ni un segundo job |
| G4 | **Conservación del progreso confirmado** | Si falla el worker, otro continúa desde el último checkpoint confirmado. Se repite como mucho un batch |
| G5 | **Reproducibilidad ante fallos** | Los batches salen siempre de la misma semilla, por lo que un job interrumpido ve los mismos datos en el mismo orden |
| G6 | **Convergencia** | Dos DBs con los mismos hechos muestran el mismo estado, sin importar en qué orden los recibieron |
| G7 | **Aislamiento** | Cada usuario ve solo sus recursos. Lo ajeno responde `404`, igual que lo inexistente |
| G8 | **Terminación** | Un job no se reintenta para siempre: tiene topes y acaba `COMPLETADO`, `FALLIDO` o `CANCELADO` mientras haya workers y estén sus datos |

### 1.3 Propiedades no garantizadas

- **Linealizabilidad.** Una lectura en otra DB puede estar desactualizada. Sin fallos, el retraso es de una ronda de sincronización (2 s) más la red. Durante una partición no tiene cota.
- **Ausencia de trabajo duplicado entre particiones.** Dos fragmentos aislados pueden entrenar el mismo job. Al restablecerse la conexión se conserva un resultado como canónico y se descarta el otro, sin combinarlos.
- **Tolerancia a fallos bizantinos.** Se asumen nodos honestos que pueden detenerse, responder con lentitud o quedar aislados, en una red de confianza.
- **Durabilidad independiente del número de DBs.** Con una sola DB alcanzable, un `200` equivale a una única copia.

---

## 2. Arquitectura sin Ray

### 2.1 Nodos y procesos

Hay tres tipos de nodo. Cada nodo es un contenedor con **un solo proceso**, por lo que la pérdida del proceso y la del nodo interrumpen los mismos servicios.

| Nodo | Proceso | Hilos principales | Disco |
|---|---|---|---|
| **DB** | `python -m distriml.db.main` | Servidor HTTP, sincronización, coordinación, descubrimiento | Registro de hechos, artefactos, identidad del nodo, caché de direcciones |
| **Worker** | `python -m distriml.worker.main` | Bucle de trabajo, renovación de lease, descubrimiento, servidor HTTP mínimo | Identidad y caché de direcciones. Sin estado imprescindible |
| **Cliente** | `python -m distriml.client` | Uno | Identidad del usuario |

```mermaid
flowchart TB
    K["Nodo cliente<br/>Consola"]
    subgraph DBS["Nodos DB: todos ejecutan el mismo programa"]
        direction LR
        D3["db3"] -->|"reenvío interno"| D1["db1<br/>COORDINADOR"]
        D1 <-->|"replicación, lease y sync"| D2["db2, db4, db5"]
    end
    subgraph WS["Nodos worker"]
        direction LR
        W1["w1"]
        W2["w2"]
        W3["w3"]
    end
    K -->|"API HTTP, a cualquier DB"| DBS
    WS -->|"piden trabajo y suben checkpoints, a cualquier DB"| DBS
```

Por claridad, el diagrama muestra únicamente los enlaces del coordinador; **todas las DBs se sincronizan entre sí**. Cualquier DB puede atender a cualquier cliente o worker.

Cada nodo DB contiene estos módulos. Las flechas indican qué módulo usa o alimenta a cuál:

```mermaid
flowchart LR
    API["API de cliente<br/>y de workers"]
    API --> ASG["Asignador<br/>de jobs"]
    API --> ESC["Camino<br/>de escritura"]
    API --> LEC["Camino<br/>de lectura"]
    API --> INF["Inferencia y<br/>estadísticas"]
    DISC["Descubrimiento"] --> SYNC["Sincronización"]
    SYNC --> ALC["Membresía y<br/>alcanzabilidad"]
    ALC --> COORD["Lease y<br/>elección"]
    COORD --> ESC
    ASG --> ESC
    ASG --> REP["Replicación de<br/>artefactos"]
    REP --> ART[("Artefactos")]
    INF --> ART
    ESC --> WAL[("Registro WAL")]
    SYNC --> WAL
    WAL --> EST["Estado<br/>derivado"]
    LEC --> EST
    INF --> EST
```

### 2.2 Despliegue para la defensa

El sistema arranca y funciona con una DB y un worker. Para tolerar **dos fallos simultáneos** se requiere un despliegue mayor, cuyo tamaño se obtiene de la regla de mayoría `Q = ⌊n/2⌋ + 1`:

| DBs | Copias al responder `200` | Copias que quedan en el peor caso si se pierden dos | Escrituras ininterrumpidas durante la detección de la caída (*) |
|---|---|---|---|
| 1 | 1 | 0 | No |
| 2 | 2 | 0 | No |
| 3 | 2 | 0 | No |
| 4 | 3 | 1 | No |
| **5** | **3** | **1** | **Sí** |

(*) Cuando las dos DBs perdidas son seguidoras. Si una de ellas es el coordinador, siempre se requiere una elección.

Con 3 DBs el sistema continuaría operando con la restante, pero un hecho recién confirmado podría residir únicamente en las dos perdidas. Por ello, el despliegue de referencia es de **5 DBs y 3 workers**. Con 4 DBs también se conserva lo confirmado, a cambio de una pausa en las escrituras. Ninguno de estos valores está fijado en el código: los umbrales se calculan a partir de las DBs alcanzables.

### 2.3 Caminos de comunicación

Todo viaja por HTTP con cuerpos JSON, salvo los artefactos, que son bytes.

| De → a | Rutas | Propósito |
|---|---|---|
| Consola → cualquier DB | API del apartado 1.1 | Operaciones del usuario |
| Worker → cualquier DB | `/worker/register`, `/worker/request-job`, `/worker/renew`, `/worker/checkpoint`, `/worker/complete`, `/worker/failure`, `/worker/unavailable` | Pedir y reportar trabajo |
| Worker → DB y DB → DB | `PUT`, `GET` y `HEAD /artifacts/{sha256}` | Mover datasets, checkpoints y modelos |
| DB → coordinador | `/peer/forward` | Reenviar las operaciones que corresponden al coordinador |
| Coordinador → DBs | `/peer/wal-append`, `/peer/lease` | Replicar un hecho y renovar el liderazgo |
| Candidata → DBs | `/peer/vote` | Elegir coordinador |
| DB ↔ DB | `/peer/digest`, `/peer/summary`, `/peer/pushpull` | Sincronizar y detectar caídas |
| Cualquier nodo → cualquier nodo | `/node/hello` | Descubrimiento |

### 2.4 Sustitución de las responsabilidades de Ray

| Responsabilidad | En la fase de Ray | Componente que la asume | Mecanismo |
|---|---|---|---|
| Ejecución remota | Llamada a un método de actor | Rutas HTTP y proceso worker | Cada operación es un mensaje explícito con su respuesta y sus errores |
| Procesos con estado | Actor de la DB y actores worker | Nodo DB y nodo worker | Son procesos del sistema operativo. El estado de la DB reside en su disco y el worker no conserva estado imprescindible |
| Localizar componentes | `ray.get_actor(nombre)` | Descubrimiento | Caché de direcciones, DNS y semillas, con un saludo que comprueba la identidad |
| Detectar nodos activos | Registro interno del cluster | Membresía y alcanzabilidad | Membresía escrita en el registro y detección local por ausencia de mensajes |
| Serializar llamadas | Un actor atiende una llamada a la vez | Coordinador | Solo el coordinador de la vista admite hechos nuevos |
| Reiniciar la DB caída | `max_restarts=-1` | Replicación y elección | No se depende de su reinicio: las demás DBs disponen de los datos y eligen otro coordinador |
| Reiniciar el worker caído | `max_restarts=-1` | Asignador de jobs | Vence su lease y otro worker continúa su job |
| Colocar la DB en un nodo | Recurso lógico `db` | Ninguno | No existe un nodo especial: todas las DBs son equivalentes |
| Repartir trabajo | Resuelto en el código del proyecto: los workers solicitaban jobs | Asignador de jobs | Se mantiene el modelo de solicitud, ya que Ray no planificaba los jobs |
| Errores de comunicación | Excepciones de Ray | Transporte y política de reintentos | Se distingue el fallo de red del rechazo del nodo remoto. El componente que llama decide si reintenta |
| Observabilidad | Consola con las salidas de los actores | Registro de eventos de cada nodo | Cada nodo imprime sus operaciones de red con los identificadores implicados |

No se reproducen las capacidades de Ray que DistriML no requiere: almacén de objetos compartido, planificación general de tareas, autoescalado y grafos de dependencias.

---

## 3. Perfil de los componentes

Todos los componentes se basan en un mismo principio: **el registro es un conjunto de hechos inmutables y las tablas se calculan a partir de él**. Ningún componente modifica una tabla directamente: todo cambio se registra como un hecho nuevo.

### 3.1 Consola

| | |
|---|---|
| **Responsabilidad** | Traducir las solicitudes del usuario a la API y reintentar sin duplicar operaciones |
| **Ubicación** | Nodo cliente |
| **Entradas y salidas** | Comandos o menú del usuario; peticiones HTTP y resultados en pantalla |
| **Estado propio** | `identity.json`: nombre local, `client_id` y último hecho escrito |
| **Dependencias** | Al menos una DB alcanzable |
| **Protocolo** | API HTTP. Cada petición lleva el `client_id` en una cabecera y cada mutación un `client_request_id` |

**Criterios de decisión.** Conoce una lista de direcciones de DBs, tomada de la configuración o de un nombre DNS. Usa una mientras responda. Si falla la conexión pasa a la siguiente, y ante un `503` espera y repite. Reutiliza siempre el mismo `client_request_id` y mantiene los reintentos al menos 30 s, más de lo que tarda en elegirse un coordinador.

**Justificación.** El cliente no conoce la topología, de modo que los cambios de coordinador no le afectan. El `client_id` son 256 bits aleatorios, de modo que dos usuarios con el mismo nombre no comparten recursos.

**Comportamiento ante fallos.** Si la consola se detiene, los jobs continúan. Al reiniciarla con el mismo fichero de identidad, el usuario recupera el acceso a todos sus recursos. Si la interrupción se produjo durante el envío de un job, debe consultar `jobs` para determinar si llegó a crearse. Si ninguna DB responde, la consola informa del error.

### 3.2 Descubrimiento

| | |
|---|---|
| **Responsabilidad** | Determinar las direcciones de los nodos con los que es posible comunicarse |
| **Ubicación** | Todos los nodos DB y worker |
| **Entradas y salidas** | Caché en disco, nombre DNS y semillas; lista de nodos que han respondido |
| **Estado propio** | `ip-cache.json`, que se puede borrar sin consecuencias |
| **Dependencias** | Ninguna imprescindible: las tres fuentes se complementan |
| **Protocolo** | `POST /node/hello` con `cluster_id`, `node_id`, `incarnation`, rol y dirección |

**Criterios de decisión.** Cada 10 s reúne las direcciones de las tres fuentes y envía un saludo a cada una. Acepta una respuesta solo si el `cluster_id` coincide. La identidad es el `node_id`, nunca la IP, por lo que una dirección reutilizada por otro nodo no provoca errores de identificación.

**Justificación.** El DNS encuentra nodos nuevos pero puede fallar. La caché funciona sin DNS pero no descubre nada nuevo. Las semillas permiten el primer arranque. El DNS solo proporciona direcciones: **la selección de la DB y el cambio a otra se deciden en el código del proyecto**.

**Comportamiento ante fallos.** Si ningún nodo responde, reintenta con esperas crecientes. Descubrir una dirección no la convierte en miembro: la pertenencia se determina en el registro.

### 3.3 API del nodo DB

| | |
|---|---|
| **Responsabilidad** | Recibir peticiones, validarlas y entregarlas al módulo que corresponde |
| **Ubicación** | Cada nodo DB |
| **Entradas y salidas** | HTTP de consolas, workers y otras DBs; respuesta `200`, `400`, `404`, `409` o `503` |
| **Estado propio** | Ninguno |
| **Dependencias** | Caminos de escritura y lectura, asignador, inferencia |
| **Protocolo** | HTTP y JSON, con un formato de error único |

**Criterios de decisión.** Rechaza con `400` un `client_id` mal formado antes de procesar la petición. Si la operación corresponde al coordinador y la DB receptora no lo es, la reenvía y devuelve su respuesta. El cliente nunca recibe una redirección.

**Justificación.** El reenvío interno oculta la topología al cliente, a cambio de un salto de red adicional.

**Comportamiento ante fallos.** Si el servidor HTTP se detiene por un error, el proceso entero termina. Se prefiere una caída completa, fácil de detectar, a un nodo que sincroniza pero no atiende peticiones. Si no responde el coordinador, devuelve `503 no_ca`.

### 3.4 Registro de hechos (WAL)

| | |
|---|---|
| **Responsabilidad** | Guardar de forma durable los hechos del sistema |
| **Ubicación** | Cada nodo DB, en `wal.csv` |
| **Entradas y salidas** | Hechos propios o recibidos; confirmación de que están en disco |
| **Estado propio** | El registro completo. Es la **única fuente de verdad** |
| **Dependencias** | Disco local |
| **Protocolo** | Interno. Solo se añade al final |

Cada hecho tiene esta forma:

| Campo | Contenido |
|---|---|
| `entry_id` | `(leader_id, incarnation, counter)`, único en todo el sistema |
| `term` | Mandato del coordinador que lo creó |
| `vc` | Reloj vectorial: hechos que el coordinador conocía al crearlo |
| `op` y `payload` | Tipo de hecho y sus datos |
| `crc32` | Comprobación de integridad de la fila |

Los tipos de hecho son `DATASET_CREATED`, `JOB_CREATED`, `JOB_ASSIGNED`, `ATTEMPT_REVOKED`, `BATCH_CONFIRMED`, `JOB_COMPLETED`, `JOB_FAILED`, `JOB_CANCELLED`, `MODEL_VERSION_DELETED`, `MEMBERSHIP_CHANGED`, `GAP_CLOSED` y `ARTIFACT_GC`.

**Criterios de decisión.** Hace `fsync` antes de confirmar. La recepción de un hecho ya almacenado no tiene efecto.

**Justificación.** La unión de dos registros es una unión de conjuntos, por lo que el resultado no depende del orden ni de las repeticiones. La `incarnation` es un identificador que el nodo genera cuando arranca con el disco vacío. Evita que un nodo que perdió su disco reutilice números de hechos antiguos.

**Comportamiento ante fallos.** Al arrancar se leen las filas y se comprueba su `crc32`. Una última fila incompleta se descarta, puesto que no llegó a confirmarse. Una fila dañada en medio se trata como pérdida de disco, y el nodo se reincorpora como nuevo y obtiene el registro de las demás DBs.

### 3.5 Estado derivado y reglas de merge

| | |
|---|---|
| **Responsabilidad** | Convertir el conjunto de hechos en tablas consultables y resolver conflictos |
| **Ubicación** | Memoria de cada nodo DB |
| **Entradas y salidas** | Hechos del registro; datasets, jobs, intentos, batches, modelos y membresía |
| **Estado propio** | Tablas en memoria, reconstruibles en cualquier momento |
| **Dependencias** | Registro |
| **Protocolo** | Interno. Función pura `estado = Resolve(hechos)` |

**Criterios de decisión.** Al llegar un hecho recalcula solo la clave afectada, por ejemplo un job. Dos hechos son causales si el reloj vectorial de uno incluye al otro, y concurrentes si no. Para los concurrentes hay una regla por tipo de dato:

| Conflicto | Regla |
|---|---|
| El mismo dataset o job creado en dos fragmentos | Comparten el id derivado, por lo que se unifican |
| Un job cancelado en un fragmento y completado en otro | Prevalece `COMPLETADO`, para no descartar un modelo ya entrenado |
| Dos intentos del mismo job | Prevalece la cadena de checkpoints más larga. Nunca se combinan dos cadenas |
| Dos modelos finales del mismo job | La versión es el `attempt_id`, por lo que no colisionan. Una queda como canónica y la otra `ORPHANED` |
| Empate | Orden total por suma del reloj vectorial y `entry_id`. Es arbitrario, pero idéntico en todas las DBs |

**Justificación.** Si el estado fuera una secuencia de actualizaciones, el resultado dependería del orden de llegada y sería necesario revertir cambios tras una partición. Al ser una función del conjunto, dos DBs con los mismos hechos siempre coinciden.

**Comportamiento ante fallos.** No presenta modos de fallo propios: si el proceso se detiene, el estado se recalcula al arrancar. Si un hecho llega antes que otro del que depende, se almacena y se resuelve cuando se recibe el que falta.

### 3.6 Membresía y alcanzabilidad

| | |
|---|---|
| **Responsabilidad** | Determinar qué nodos pertenecen al cluster y cuáles son alcanzables |
| **Ubicación** | Cada nodo DB |
| **Entradas y salidas** | Hechos `MEMBERSHIP_CHANGED` y mensajes de sincronización; conjunto `reachable` |
| **Estado propio** | Instante del último contacto con cada DB, solo en memoria |
| **Dependencias** | Sincronización, estado derivado y descubrimiento |
| **Protocolo** | Alta con una petición al coordinador. Estados `JOINING → ACTIVE → LEAVING → REMOVED` |

**Criterios de decisión.** Una DB cuenta como alcanzable si está `ACTIVE`, el último contacto se produjo hace menos de 6 s, está al día y tiene la `incarnation` esperada. Si se pierde el contacto pasa a `FAILED` y, al reaparecer, a `CATCHING_UP` hasta que recupera los hechos que le faltan.

**Justificación.** `FAILED` y `CATCHING_UP` **no se escriben en el registro**: son observaciones locales de cada DB, y dos DBs pueden discrepar durante una partición. El sistema no intenta distinguir si un nodo se ha detenido, responde con lentitud o está aislado; actúa en función de lo que observa.

**Primer arranque.** Si alguna DB responde, la nueva solicita su alta y pasa por `JOINING`. Si ninguna responde, opera como vista de una sola DB y se une a las demás cuando las descubre.

**Comportamiento ante fallos.** Un falso positivo no afecta a la corrección: la DB sospechosa deja de contar hasta que demuestra estar al día.

### 3.7 Coordinación: lease y elección

| | |
|---|---|
| **Responsabilidad** | Garantizar un único coordinador dentro de una vista |
| **Ubicación** | Cada nodo DB. Actúa en la de **menor id** entre las alcanzables |
| **Entradas y salidas** | `reachable`; coordinador actual y su `term` |
| **Estado propio** | Lease vigente (si coordina) y a quién ha prometido su voto, en memoria |
| **Dependencias** | Alcanzabilidad y reloj monótono local |
| **Protocolo** | `/peer/vote` y `/peer/lease` |

**Criterios de decisión.**

1. El coordinador renueva su lease de 10 s cada tercio de ese tiempo y necesita la mayoría de `reachable`.
2. Cada DB que acepta promete no apoyar a otro coordinador durante ese plazo.
3. Si no consigue la mayoría, deja de coordinar de inmediato.
4. Cuando vence la promesa, la alcanzable de menor id pide votos con un `term` mayor. Una DB vota si no tiene otra promesa vigente y la candidata contiene todos los hechos que la votante conoce como confirmados.
5. Una DB de menor id que se reincorpora no desplaza al coordinador de forma inmediata. Debe permanecer 10 s estable y al día; entonces el coordinador actual le cede la función.

**Justificación.** El criterio del menor id es determinista y sencillo de verificar. El lease evita dos coordinadores dentro de una misma vista. Las duraciones se miden en el reloj local de cada nodo, con 1 s de margen, por lo que no se requieren relojes sincronizados. Se descartó Raft porque, con una sola DB activa, no existe mayoría de un conjunto fijo y el sistema se detendría.

**Comportamiento ante fallos.** Si falla el coordinador, las escrituras devuelven `503` hasta que se elige otro. Con los valores por defecto la cota de diseño es de unos 12 s. Las lecturas y las predicciones continúan disponibles. En una partición puede existir un coordinador por fragmento; es una consecuencia asumida del diseño.

### 3.8 Camino de escritura

| | |
|---|---|
| **Responsabilidad** | Admitir un hecho nuevo y decidir cuándo está confirmado |
| **Ubicación** | La DB coordinadora. Las demás reenvían |
| **Entradas y salidas** | Operación validada; `200` con su `entry_id`, o `503` |
| **Estado propio** | Confirmaciones pendientes, en memoria |
| **Dependencias** | Coordinación, registro, alcanzabilidad |
| **Protocolo** | `/peer/wal-append` hacia las DBs de la vista |

**Criterios de decisión.** Fija una instantánea `R0` de las DBs alcanzables, escribe el hecho en su disco y lo envía a todas. Responde `200` **solo si conserva el lease y la mayoría de `R0`, contándose ella, lo ha escrito con `fsync`**. Espera hasta 4 s; si no llegan, responde `503 no_confirm`.

**Justificación.** Fijar `R0` al admitir impide que el umbral cambie a mitad de una escritura. Esperar a la mayoría, y no a la totalidad, evita que una DB lenta condicione a las demás.

**Comportamiento ante fallos.** Un hecho con `503` puede sobrevivir y propagarse por la sincronización. Por eso los ids de datasets y jobs se derivan de `(client_id, client_request_id)`: un reintento, incluso contra otro coordinador, apunta a la misma entidad.

### 3.9 Camino de lectura

| | |
|---|---|
| **Responsabilidad** | Responder consultas |
| **Ubicación** | Cada nodo DB |
| **Entradas y salidas** | Consulta con `client_id`; datos propios del usuario |
| **Estado propio** | Ninguno |
| **Dependencias** | Estado derivado. El coordinador, solo si se pide lectura consistente |
| **Protocolo** | HTTP. Reenvío al coordinador con `?consistent=true` |

**Criterios de decisión.** Por defecto responde con su estado local. Con `consistent=true` responde el coordinador, tras comprobar que su lease sigue vigente.

**Justificación.** La lectura local mantiene la consulta disponible sin coordinador. La consistente se reserva para los casos en que se requiere un dato actualizado, aunque implique mayor espera.

**Comportamiento ante fallos.** Sin coordinador, la lectura consistente devuelve `503` y la local sigue funcionando.

### 3.10 Sincronización

| | |
|---|---|
| **Responsabilidad** | Hacer converger los registros de todas las DBs y servir de señal de actividad |
| **Ubicación** | Cada nodo DB, cada 2 s, con todas las demás |
| **Entradas y salidas** | Resúmenes y hechos de otras DBs; hechos que faltaban |
| **Estado propio** | Huella del conjunto de hechos y mayor contador contiguo por autor |
| **Dependencias** | Registro y direcciones de descubrimiento |
| **Protocolo** | `digest` → `summary` → `pushpull` |

**Criterios de decisión.**

1. Envía un `digest` con una huella de su conjunto: la suma de los SHA-256 de cada `entry_id`.
2. Si la otra DB tiene la misma huella, el intercambio concluye.
3. Si difieren, intercambian resúmenes y cada una envía, por lotes, exactamente los hechos que faltan a la otra.
4. Cada 10 rondas comparan resúmenes aunque las huellas coincidan.

**Justificación.** La huella se actualiza en tiempo constante y no depende del orden. El envío directo del coordinador es el camino rápido y la sincronización es el de reparación. El mismo mecanismo sirve para propagar hechos, recuperar un nodo y reconciliar una partición, lo que reduce los caminos que deben probarse. La comunicación entre todas las DBs cuesta `O(N²)` mensajes, aceptable para un número reducido de DBs.

**Comportamiento ante fallos.** Si una DB no responde, se reintenta en la siguiente ronda. Un hecho inválido se descarta sin impedir los demás. Si un nodo perdió el disco y dejó un número de hecho ausente en todas las DBs, el coordinador cierra ese hueco con `GAP_CLOSED`, solo cuando esa `incarnation` ya no puede volver.

### 3.11 Asignador de jobs

| | |
|---|---|
| **Responsabilidad** | Entregar jobs, vigilar a los workers y reasignar |
| **Ubicación** | La DB coordinadora |
| **Entradas y salidas** | Peticiones de workers; asignaciones, confirmaciones y revocaciones |
| **Estado propio** | Última renovación de cada worker, en memoria. Las asignaciones están en el registro |
| **Dependencias** | Camino de escritura, estado derivado, replicación de artefactos |
| **Protocolo** | Rutas `/worker/*` |

**Criterios de decisión.** Entrega el job pendiente más antiguo cuyos datos estén disponibles. Antes de responder escribe `JOB_ASSIGNED` con un `attempt_id` nuevo y el checkpoint de partida. Solo acepta operaciones del intento vigente, de modo que un worker lento cuyo intento fue revocado no puede alterar el estado del job. Si un worker no renueva en 10 s más 1 s de margen, revoca su intento.

Cada motivo de revocación tiene su propio tope:

| Motivo | Causa | Tope |
|---|---|---|
| `WORKER_ERROR` | El entrenamiento falló | 5 |
| `WORKER_LOST` | Se perdió el contacto | 20 |
| `NEVER_STARTED`, `ARTIFACT_UNAVAILABLE` | El intento no llegó a comenzar o faltaba un artefacto | 50 en total |
| `CANCEL` | Lo canceló su dueño | No cuenta |

**Justificación.** El modelo de solicitud por parte de los workers evita tener que conocer su número o su carga: un worker ocupado no solicita trabajo. Separar los topes evita que los fallos de nodos agoten el presupuesto de reintentos de un job correcto.

**Comportamiento ante fallos.** Si falla el coordinador, el nuevo obtiene las asignaciones del registro y concede 10 s de gracia para que los workers vuelvan a registrarse. Si se perdió el último checkpoint, la pérdida se registra como un hecho y el job retrocede al anterior disponible.

### 3.12 Artefactos y su replicación

| | |
|---|---|
| **Responsabilidad** | Guardar datasets, checkpoints y modelos, y mantener copias suficientes |
| **Ubicación** | Disco de cada nodo DB |
| **Entradas y salidas** | Bytes identificados por su SHA-256 |
| **Estado propio** | Un fichero por artefacto |
| **Dependencias** | Otras DBs, para copiar |
| **Protocolo** | `PUT`, `GET` y `HEAD /artifacts/{sha256}` |

**Criterios de decisión.** Antes de confirmar un hecho que menciona un artefacto, el coordinador comprueba que está en la mayoría de `R0`. Si falta, lo copia; si no es posible, solicita al worker que reintente. Las demás DBs lo obtienen posteriormente.

**Justificación.** El registro lleva solo el hash, por lo que los ficheros grandes no se almacenan en él. El hash identifica y verifica a la vez: dos copias nunca discrepan y repetir una subida no tiene efecto.

**Comportamiento ante fallos.** Se escribe en un temporal, se hace `fsync` y se renombra, de modo que nunca existe un fichero incompleto. Si el hash no coincide al leer, se pide a otra DB.

### 3.13 Inferencia y estadísticas

| | |
|---|---|
| **Responsabilidad** | Realizar predicciones con modelos propios y contabilizar su uso |
| **Ubicación** | Cada nodo DB |
| **Entradas y salidas** | Modelo y características; predicción |
| **Estado propio** | Caché de modelos y contadores por nodo |
| **Dependencias** | Estado derivado y artefactos |
| **Protocolo** | `POST /predict`. Los contadores viajan en el `digest` |

**Criterios de decisión.** Usa la versión canónica salvo que se solicite otra. No pasa por el coordinador ni escribe en el registro. Cada DB incrementa solo sus contadores; al combinarlos se toma el máximo de cada uno y el total es la suma.

**Justificación.** Predecir es la operación más frecuente y no debe depender de la existencia de un coordinador. La combinación por máximo permite recibir contadores repetidos sin contabilizarlos dos veces.

**Comportamiento ante fallos.** Si la DB no tiene el fichero del modelo, lo pide a otra. Si aún no conoce el modelo, responde `404` y se puede reintentar tras una ronda de sincronización. Perder contadores recientes solo afecta a la estadística.

### 3.14 Worker

| | |
|---|---|
| **Responsabilidad** | Entrenar un job por batches |
| **Ubicación** | Nodo worker |
| **Entradas y salidas** | Asignación, dataset y checkpoint; checkpoints, métricas y modelo final |
| **Estado propio** | Ninguno durable: el progreso reside en las DBs |
| **Dependencias** | Al menos una DB alcanzable con coordinador |
| **Protocolo** | Rutas `/worker/*` y artefactos |

**Criterios de decisión.** Cuando está libre, solicita trabajo cada 2 s. Por cada batch entrena, sube el checkpoint y espera la confirmación antes de seguir. Un hilo aparte renueva el lease. Si su lease vence según su propio reloj, abandona el intento sin esperar notificación.

**Justificación.** Un checkpoint por batch acota la pérdida a un batch. Los batches dependen solo de la semilla, las filas y el número de batch, por lo que repetir uno produce los mismos datos. Los workers solo ejecutan algoritmos del catálogo, nunca código del usuario.

**Comportamiento ante fallos.** Si se detiene, otro worker continúa su job desde el último checkpoint confirmado. Si falla la DB que usa, prueba con otra. Si no hay coordinador, espera y se registra de nuevo.

---

## 4. Operación de extremo a extremo

Se describe una petición concreta: **entrenar una regresión logística con el dataset iris**. Son 150 filas, batches de 10 y 5 épocas, es decir, 75 batches. Hay 5 DBs, `db1` coordina y la consola habla con `db3`. El dataset se ha registrado previamente.

```mermaid
sequenceDiagram
    participant K as Consola
    participant D3 as db3
    participant D1 as db1 (coordinador)
    participant DS as db2, db3, db4, db5
    participant W as worker w1

    K->>D3: POST /jobs (client_request_id)
    D3->>D1: reenvío interno
    Note over D1: valida, fija R0 = 5 DBs<br/>escribe JOB_CREATED con fsync
    D1->>DS: /peer/wal-append
    DS-->>D1: confirmaciones
    Note over D1: 3 de 5 copias y lease vigente
    D1-->>D3: 200 job_id
    D3-->>K: 200 job_id

    W->>D1: request-job (vía cualquier DB)
    Note over D1: confirma JOB_ASSIGNED
    D1-->>W: attempt a1, batch 1 de 75
    W->>D1: GET dataset por SHA-256

    loop batches 1 a 75
        Note over W: entrena el batch k
        W->>D1: PUT checkpoint y métricas
        D1->>DS: copia el fichero y replica BATCH_CONFIRMED
        DS-->>D1: confirmaciones
        D1-->>W: CONFIRMED
    end

    W->>D1: modelo final y complete
    Note over D1: confirma JOB_COMPLETED
    D1-->>W: aceptado
    K->>D3: GET /jobs/id
    D3-->>K: COMPLETADO 75/75
    K->>D3: POST /predict
    D3-->>K: predicción
```

| Paso | Mensaje | Decisión | Cambio de estado |
|---|---|---|---|
| 1. Enviar | Consola → `db3`: `POST /jobs` | La consola genera el `client_request_id` | Ninguno |
| 2. Reenviar | `db3` → `db1`: `/peer/forward` | `db3` no es el coordinador | Ninguno |
| 3. Validar | En `db1` | Algoritmo del catálogo, hiperparámetros válidos, dataset propio y disponible | Ninguno; si falla, `400` o `503` |
| 4. Admitir | En `db1` | `R0` son las 5 DBs, `Q = 3`. El `job_id` se deriva de la petición | `JOB_CREATED` en el disco de `db1` |
| 5. Confirmar | `db1` → las demás: `/peer/wal-append` | Hay 3 copias con `fsync` y el lease sigue vigente | Job `PENDIENTE`, durable |
| 6. Asignar | `w1` → `/worker/request-job` | Es el job pendiente más antiguo y su dataset está disponible | `JOB_ASSIGNED`; job `EN_EJECUCION` |
| 7. Entrenar `k` | `PUT /artifacts`, `/worker/checkpoint` | El intento es el vigente y el fichero está en 3 DBs | `BATCH_CONFIRMED`; avanza el progreso |
| 8. Cerrar | `/worker/complete` | El modelo final está en 3 DBs | `JOB_COMPLETED`; aparece el modelo |
| 9. Consultar | `GET /jobs/{id}` | Lectura local en `db3` | Ninguno |
| 10. Predecir | `POST /predict` | El modelo es del solicitante | Solo contadores de uso |

**Estado autoritativo en cada momento.** Hasta el paso 5 no existe compromiso con el cliente. A partir de él, el job se conserva aunque fallen dos DBs cualesquiera. El progreso lo determina siempre el último `BATCH_CONFIRMED`, no el worker.

**Si se pierde la respuesta del paso 5**, la consola repite la petición con el mismo identificador. Se deriva el mismo `job_id`, el coordinador ve que ya existe y devuelve el mismo resultado.

---

## 5. Dos fallos y recuperación

### 5.1 Justificación de la agrupación

La exigencia es mantener la funcionalidad del cliente y recuperarse cuando fallan a la vez **dos componentes cualesquiera**: dos procesos, dos nodos, o un proceso y otro nodo.

En este diseño cada nodo ejecuta un solo proceso. Por tanto, los tres casos interrumpen los mismos servicios y se diferencian únicamente en la forma de reincorporación del nodo:

| Reincorporación | Comportamiento |
|---|---|
| Con su disco | Conserva registro e `incarnation`. Pasa por `CATCHING_UP` y recibe solo lo que le falta |
| Con el disco vacío | `incarnation` nueva. Entra como `JOINING` y recibe el registro completo |
| No se reincorpora | El sistema continúa con los nodos restantes |

Los módulos dentro de una DB no fallan por separado: si uno es irrecuperable, termina el proceso. Basta, por tanto, con estudiar cuatro roles: **coordinador (C)**, **DB seguidora (S)**, **worker (W)** y **consola (K)**. Las DBs seguidoras son intercambiables porque ejecutan el mismo programa y guardan lo mismo. Los workers también, porque no guardan nada durable. No existe la pareja C+C: en una vista hay un solo coordinador.

### 5.2 Propiedades que se conservan en todos los casos

Con 5 DBs y 3 workers, tras perder dos componentes cualesquiera:

1. **Quedan al menos 3 DBs y 1 worker.** Se mantienen el almacenamiento y el cómputo.
2. **Queda al menos una copia de todo lo confirmado.** Un hecho confirmado y los ficheros que menciona están en 3 DBs; perder 2 deja 1, incluso si se pierden los discos.
3. **Se puede elegir coordinador.** La mayoría se calcula sobre las DBs alcanzables, no sobre las 5 iniciales.
4. **El cliente dispone de un punto de acceso.** Cualquier DB activa puede atenderlo.

Estas cuatro propiedades no dependen de la pareja que falle; solo varía la duración de la interrupción.

### 5.3 Análisis de todas las parejas

Los tiempos son **cotas de diseño** con los parámetros por defecto, no mediciones. Las medidas corresponden a la fase de verificación.

| Pareja | Servicio interrumpido | Recuperación | Efecto observado por el cliente |
|---|---|---|---|
| **C + S** | Escrituras y asignación, hasta elegir coordinador (unos 12 s) | Las 3 DBs restantes marcan como `FAILED` a las perdidas, vence la promesa y coordina la de menor id | Lecturas y predicciones normales. El envío de un job tarda más; la consola reintenta automáticamente |
| **S + S** | Ninguno en las escrituras: permanecen activas 3 de 5 | A los 6–8 s dejan de contarse y el umbral baja a 2 de 3 | Si utilizaba una de las DBs perdidas, la consola cambia de DB |
| **C + W** | Escrituras (unos 12 s) y el job de ese worker (hasta unos 28 s) | Se elige coordinador, vence la gracia y otro worker continúa | El job se detiene en un batch y después continúa |
| **S + W** | Solo el job de ese worker (hasta unos 17 s) | Vence el lease, se revoca el intento y otro worker continúa | Igual que en C + W, con una interrupción menor |
| **W + W** | Los jobs de esos dos workers | El tercer worker los continúa uno a uno | Menor velocidad de entrenamiento; el resto del servicio no se ve afectado |
| **K + cualquiera** | La sesión del usuario, además del efecto del otro fallo | Se abre la consola de nuevo con su identidad | Encuentra sus jobs avanzados o terminados |
| **K + K** | Dos sesiones | Igual que en el caso anterior | Ningún efecto sobre el sistema ni sobre los jobs |

Quedan cubiertas las nueve combinaciones posibles de roles: C+S, C+W, C+K, S+S, S+W, S+K, W+W, W+K y K+K.

Si los dos fallos ocurren a la vez que una partición, cada fragmento con una DB sigue operando y se aplica el apartado 3.5 al reunirse. Este caso excede el requisito de dos fallos, pero emplea el mismo mecanismo.

### 5.4 Caso representativo: coordinador y worker que entrena

Se analiza la pareja C+W por ser la de recuperación más larga, ya que fallan simultáneamente el nodo que decide y el que ejecuta. Se retoma el job del apartado 4. `db1` ha confirmado el batch 31 y `w1` está con el 32. En ese instante fallan `db1` y `w1`.

```mermaid
sequenceDiagram
    participant K as Consola
    participant D1 as db1
    participant W1 as w1
    participant D2 as db2
    participant DS as db3, db4, db5
    participant W2 as w2

    Note over D1,W1: t = 0: fallan db1 y w1<br/>batch 31 confirmado
    K->>DS: GET /jobs/id
    DS-->>K: EN_EJECUCION 31/75
    Note over D2,DS: unos 6 a 8 s: db1 pasa a FAILED<br/>reachable = 4 DBs, Q = 3
    K->>DS: POST /jobs (otro job)
    DS-->>K: 503 no_ca
    Note over D2,DS: hasta unos 12 s: vence la promesa a db1
    D2->>DS: /peer/vote con term + 1
    DS-->>D2: votos
    Note over D2: db2 coordina y da 10 s de gracia
    K->>DS: reintento, mismo client_request_id
    DS->>D2: reenvío interno
    D2-->>K: 200 job_id
    Note over D2: hasta unos 22 s: w1 no volvió<br/>ATTEMPT_REVOKED (WORKER_LOST)
    W2->>D2: request-job
    D2-->>W2: attempt a2, base = (a1, 31)
    W2->>DS: GET checkpoint 31 y dataset
    Note over W2: continúa en el batch 32
    W2->>D2: batches 32 a 75 y modelo final
    K->>DS: GET /jobs/id
    DS-->>K: COMPLETADO 75/75
    Note over D1,D2: db1 vuelve, se pone al día<br/>y tras 10 s estable recupera la función
```

| Momento | Suceso | Justificación |
|---|---|---|
| Inicio | Fallan `db1` y `w1` | El batch 31 y su checkpoint están en 3 DBs: permanecen al menos 2 copias |
| Detección | Las demás dejan de recibir mensajes de `db1` y la marcan `FAILED` | No se escribe en el registro: es una observación local |
| Elección | `db2` pide votos cuando vence la promesa a `db1` | No puede haber dos coordinadores en la vista. Si a `db2` le faltaba algo confirmado que otra DB conoce, no obtiene el voto de esta hasta sincronizarse |
| Gracia | `db2` espera a que los workers se presenten | Un worker que solo perdió al coordinador conserva su intento si se registra a tiempo |
| Revocación | `w1` no aparece y se escribe `ATTEMPT_REVOKED` | Desde aquí, un mensaje tardío de `w1` se rechaza |
| Reasignación | Tras una espera de 4 s, `w2` pide trabajo y recibe `a2` con base en el batch 31 | La base está en el registro, no en la memoria de un nodo |
| Continuación | `w2` entrena del 32 al 75 | El batch 32 son las mismas filas que tenía `w1` |
| Regreso | `db1` vuelve, recibe lo que le falta y después `db2` le cede la función | Una DB atrasada no coordina |

**El caso límite** es el batch 32. Es posible que `db1` lo escribiera en su disco y fallara antes de enviarlo. El worker no recibió `CONFIRMED`, por lo que no se incumple ninguna garantía. Al reincorporarse `db1`, ese hecho se une al registro. Es concurrente con la revocación, por lo que se conserva, y prevalece la cadena más larga:

- Si `a2` ya tiene confirmado el batch 32 o uno posterior, prevalece `a2`. En caso de empate se prefiere el intento no revocado.
- Si `a2` aún no ha confirmado el 32, prevalece la cadena de `a1`, que llega a 32. `a2` queda descartado, su worker lo descubre al renovar el lease y el job continúa desde el 33 con un intento nuevo.

En ningún caso se combinan las dos cadenas ni se pierde un batch confirmado.

**Comportamiento observado por el cliente.** Las consultas y predicciones permanecen disponibles durante todo el fallo. Crear un job tarda más, pero termina en `200` con un solo job. El entrenamiento se detiene en 31/75, se reanuda y finaliza. `GET /jobs/{id}` muestra dos intentos: el de `w1`, `REVOCADO` por `WORKER_LOST`, y el de `w2`, con base en el batch 31.

### 5.5 Verificación propuesta

El caso se reproduce con contenedores reales. El job se ejecuta una vez sin fallos y otra deteniendo simultáneamente `db1` y `w1` con `docker kill`, y se comparan ambos resultados.

| Afirmación | Evidencia | Criterio de rechazo |
|---|---|---|
| No se pierde ningún hecho confirmado | El `entry_id` de cada `200` recibido está en el `wal.csv` de las DBs supervivientes | Falta alguno |
| No se duplica el job | Tras los reintentos, `GET /jobs` muestra un job por `client_request_id` | Aparecen dos |
| Se repite como mucho un batch | `base_batch` del segundo intento es igual al último batch confirmado | Es menor |
| El resultado no cambia | Las métricas finales coinciden con las de la ejecución sin fallos | Difieren |
| Las lecturas no se interrumpen | Un cliente que consulta cada 0,5 s una DB activa recibe siempre `200` | Se produce un error en una DB activa |
| El sistema converge | Al volver `db1`, las 5 DBs tienen la misma huella del registro | Siguen difiriendo pasadas unas rondas |
| La pausa está acotada | Tiempo entre el último `200` y el siguiente, medido por el cliente | Supera la cota de 12 s con margen de red |

La prueba debe repetirse con todas las parejas de la tabla 5.3, con el disco intacto y con el disco borrado.

---

## 6. Estado de la implementación

Este informe describe la arquitectura completa. En la fecha de entrega, el grado de implementación es el siguiente:

| Parte | Estado |
|---|---|
| Consola, catálogo, entrenamiento por batches, workers, descubrimiento, registro, estado derivado, asignación, artefactos en una DB, inferencia | Implementado. Probado con una DB y varios workers como procesos reales, incluida la detención forzada de un worker y de la DB durante un job |
| Sincronización entre DBs | Implementada y probada con varias DBs simuladas en memoria. Falta integrarla y probarla en red |
| Alcanzabilidad, confirmación por mayoría, replicación de artefactos | Diseñado, es el siguiente paso |
| Lease, elección, reenvío al coordinador, lectura consistente | Diseñado, pendiente |
| Entrada de DBs con disco vacío, cierre de huecos, pruebas de partición | Diseñado, pendiente |
| Cambio de DB desde la consola con reintentos de 30 s | Pendiente: la consola actual utiliza una sola dirección |

Las garantías con varias DBs son, por tanto, las que el diseño debe cumplir. Su comprobación corresponde a la fase de verificación.
