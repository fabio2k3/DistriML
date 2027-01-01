# DistriML: decisiones, dependencias y límites

Este documento acompaña a [`INFORME_ARQUITECTURA.md`](INFORME_ARQUITECTURA.md). Recoge las alternativas consideradas, la justificación de cada elección, las dependencias utilizadas y los límites asumidos.

## 1. Registro de decisiones

| Requisito | En la fase de Ray | Alternativas | Diseño seleccionado | Justificación y coste |
|---|---|---|---|---|
| **Comunicación** | Llamadas a actores | HTTP y JSON, gRPC, sockets propios | HTTP y JSON | Los mensajes son legibles y reproducibles con herramientas estándar. Coste: mayor tamaño y latencia |
| **Descubrimiento** | Nombres de actor | Lista estática, registro central, gossip, DNS | Caché, DNS y semillas | Ninguna fuente es imprescindible. Un registro central sería otro punto de fallo |
| **Membresía** | Ray | Lista fija, gossip, registro replicado | Hechos en el registro, y sospecha local | Los estados permanentes se replican; los transitorios no se almacenan en el registro |
| **Estado** | Actor con tablas CSV | Disco local, primario y réplicas, registro replicado, CRDT | Registro replicado como conjunto de hechos | Converge por unión. Coste: guardar el registro completo |
| **Consistencia ante partición** | No aplicaba: una sola DB | Detener la minoría u operar en todos los fragmentos | Operar en todos los fragmentos | Debe funcionar con una sola DB. Coste: trabajo duplicado y lecturas atrasadas |
| **Líder** | El único actor | Raft, mayor IP, menor id con lease | Menor id con lease | Determinista y válido con cualquier número de DBs. Coste: una pausa al cambiar |
| **Confirmar una escritura** | Escrita en disco por el actor | Una copia, mayoría, todas | Mayoría de las DBs alcanzables | Equilibrio entre durabilidad y espera |
| **Ordenar hechos** | Una llamada a la vez | Hora del sistema, reloj de Lamport, híbrido, vectorial | Reloj vectorial por hecho | Distingue causal de concurrente sin confiar en relojes. Crece con el número de coordinadores que ha habido |
| **Reparar diferencias** | No aplicaba | Enviar todo, árbol de Merkle, huella y resumen | Huella y resumen | Un hash por par si no hay cambios, y solo la diferencia si los hay |
| **Repartir jobs** | Los workers solicitan trabajo | Envío desde el coordinador, solicitud del worker | Solicitud del worker | No requiere conocer la carga de los workers. Coste: hasta 2 s de espera en reposo |
| **Worker caído** | Lease, y Ray recreaba el actor | Reinicio, lease y reasignación | Lease y reasignación | El trabajo no depende de la recuperación del nodo |
| **DB caída** | Ray recreaba el actor | Reinicio, réplica pasiva, elección | Elección entre DBs equivalentes | No existe un nodo especial |
| **Reintentos** | `client_request_id` | Sin reintentos, tabla de peticiones, ids derivados | Ids derivados de la petición | Deduplica incluso si cada intento llega a un fragmento distinto |
| **Ficheros grandes** | En la DB | Dentro del registro, almacén aparte | Aparte, por SHA-256 | El registro queda ligero y las copias se verifican solas |
| **Conflicto entre intentos** | No aplicaba | El más reciente, combinación, cadena más larga | Cadena más larga, sin combinación | Combinar checkpoints produciría un modelo incoherente |

## 2. Respuesta a las preguntas de diseño

| Pregunta | Respuesta |
|---|---|
| Comunicación | HTTP y JSON entre procesos; bytes para artefactos |
| Identidad | Usuario: 256 bits aleatorios. Nodo: `node_id` configurado e `incarnation`. Hecho: `(autor, incarnation, contador)`. Job y dataset: derivados de la petición. Artefacto: su SHA-256 |
| Descubrimiento | Caché en disco, DNS y semillas, con saludo que comprueba el `cluster_id` |
| Membresía | Hechos en el registro; `FAILED` y `CATCHING_UP` son observaciones locales |
| Propiedad del estado | El registro. Dentro de una vista solo el coordinador añade hechos |
| Durabilidad | Cuando la mayoría de las DBs alcanzables ha hecho `fsync` |
| Replicación | El registro completo en todas las DBs; los artefactos, en la mayoría antes de confirmar y en el resto después |
| Consistencia | Eventual con convergencia. Dentro de una vista se puede pedir la lectura del coordinador |
| Reintentos | Todas las mutaciones del cliente y las operaciones de los workers son repetibles |
| Detección de fallos | 6 s sin mensajes. Una sospecha equivocada solo saca a la DB del recuento hasta que se pone al día |
| Particiones | Todos los fragmentos con al menos una DB mantienen lecturas y escrituras |
| Recuperación | Con disco, recibe lo que falta. Sin disco, entra como nodo nuevo |
| Reconciliación | Unión de hechos y reglas deterministas |
| Planificación | El coordinador entrega el job pendiente más antiguo al worker que lo solicita |
| Contrapresión | Ver apartado 5 |
| Observabilidad | Ver apartado 6 |
| Seguridad | Ver apartado 7 |

## 3. Historias observables por un cliente

- **Después de un `200`, otra DB puede no mostrarlo todavía.** Si se crea un job a través de `db3` y se consulta inmediatamente en `db5`, la respuesta puede ser `404`. El job aparece tras una ronda de sincronización.
- **El progreso no retrocede en una misma DB sin fallos.** Tras una partición sí puede cambiar la lista de intentos, al incorporarse el trabajo del otro fragmento.
- **Un job cancelado puede acabar `COMPLETADO`**, pero solo si otro fragmento lo terminó sin conocer la cancelación.
- **Dos clientes que usan DBs distintas pueden ver los hechos en momentos distintos**, pero convergen al mismo estado final.

## 4. Lenguaje y dependencias

**Elección de Python frente a Go.** La función del sistema es entrenar y servir modelos de scikit-learn. El checkpoint es el propio estimador serializado, y lo escriben los workers y lo cargan las DBs para predecir. Implementar los servicios en Go exigiría mantener un segundo proceso en Python junto a cada uno, con un protocolo y un modo de fallo adicionales. Ninguna de las librerías utilizadas reparte trabajo, replica datos, elige líder ni gestiona reintentos.

| Dependencia | Uso | Decisiones distribuidas que delega |
|---|---|---|
| FastAPI, Uvicorn, Pydantic | Recibir HTTP y validar cuerpos | Ninguna |
| httpx | Enviar las peticiones de la consola | Ninguna. Los reintentos se implementan en la consola |
| `urllib` (estándar) | Enviar peticiones entre nodos | Ninguna. Las redirecciones están desactivadas |
| NumPy, scikit-learn | Calcular un batch en un solo proceso | Ninguna |
| Docker | Aislar nodos y conectar la red | Ninguna. No se utilizan políticas de reinicio, balanceadores ni Compose |
| DNS de la red de contenedores | Devolver direcciones de DBs | Ninguna. La comprobación de actividad, la selección y el cambio de DB se implementan en el proyecto |

## 5. Sobrecarga

- **Entrenamiento:** cada worker ejecuta un único job y solicita otro al terminar. El trabajo excedente permanece en la cola.
- **Reintentos:** la consola aumenta la espera tras cada fallo de conexión y el número de intentos es finito. Como los reintentos no crean entidades nuevas, no multiplican el trabajo.
- **Jobs fallidos:** tras perder un worker, la espera se duplica hasta 60 s, y cada motivo tiene un tope.
- **Tamaño:** un dataset no puede superar 5 MB.
- **Límite asumido:** no existe un cupo de jobs pendientes ni reparto equitativo entre usuarios. Un usuario que envíe muchos jobs puede retrasar a los demás.

## 6. Observabilidad

- Cada nodo imprime sus operaciones de red con origen, destino, resultado y duración.
- Los identificadores de job, intento, nodo y hecho permiten seguir una misma operación entre los logs de varios nodos.
- `wal.csv` es un fichero de texto legible que contiene la historia completa.
- `GET /jobs/{id}` muestra cada intento, su worker, su motivo de revocación y el batch de partida.
- La comparación de las huellas del registro de dos DBs permite comprobar si han convergido.

## 7. Modelo de confianza

- Los nodos son honestos y la red es de confianza. No hay autenticación entre nodos ni cifrado.
- El `client_id` actúa como una capacidad: quien lo conoce puede operar como ese usuario. No es adivinable en la práctica y la consola solo lo muestra de forma explícita. Si se pierde el fichero, se pierde el acceso.
- Una operación sobre un recurso ajeno responde `404`.
- Repetir una petición ya aceptada no tiene efecto, y repetir su identificador con otro contenido da `409`.
- Los modelos se serializan con `pickle`, que no es seguro frente a ficheros manipulados. Se asume este riesgo porque solo los workers los generan. El hash garantiza la integridad, no la autenticidad.

## 8. Mecanismos omitidos

| Mecanismo | Motivo de la omisión |
|---|---|
| Transacciones entre varios nodos (2PC) | Cada hecho afecta a una sola entidad y lo decide un solo coordinador |
| Particionar los datos (hash consistente, DHT) | El registro es pequeño y se requiere una copia completa en cada DB |
| Gossip | Con un número reducido de DBs, la comunicación directa entre todas es más simple |
| Consenso con mayoría fija (Raft, Paxos) | Se detendría con una sola DB activa, lo que contradice el requisito principal |
| Cola de mensajes externa | La cola es el conjunto de jobs pendientes del registro |
| Autoescalado | Basta con iniciar un worker para que comience a solicitar trabajo |

## 9. Parámetros

| Parámetro | Valor | Justificación |
|---|---|---|
| Ronda de sincronización | 2 s | Acota el atraso de las lecturas |
| Sospecha de caída | 6 s | Tres rondas: tolera perder dos mensajes seguidos |
| Espera de confirmaciones | 4 s | Inferior al tiempo de sospecha, para responder antes al cliente |
| Lease de coordinador y de worker | 10 s | Cinco rondas |
| Margen por deriva de relojes | 1 s | 10 % del lease |
| Estabilidad antes del relevo | 10 s | Una DB inestable no provoca cambios de coordinador |
| Cierre de huecos | 20 s | Diez rondas, y solo si el autor ya no puede volver |
| Redescubrimiento | 10 s | Los nodos nuevos no son urgentes |
| Checkpoint | Cada batch | Se pierde como mucho un batch |

Todos se cambian con variables de entorno. Bajar la sospecha de caída acorta las pausas, a cambio de más falsos positivos.

## 10. Límites asumidos

1. La durabilidad de un `200` es relativa a las DBs alcanzables. Si alguna no estaba disponible, el número de copias es menor.
2. Tras dos fallos, otros dos fallos solo están cubiertos cuando las DBs afectadas se han reincorporado y están al día.
3. Puede haber un coordinador por fragmento, y por tanto trabajo duplicado.
4. Sin coordinador no hay escrituras: una pausa de unos 12 s según el diseño.
5. El coordinador es el cuello de botella de las escrituras de su vista.
6. El registro no se compacta: crece con el uso, y un nodo nuevo lo recibe entero.
7. El número de mensajes de sincronización crece con el cuadrado de las DBs.
8. El orden entre hechos concurrentes es arbitrario, aunque igual para todos. No significa «el más reciente».
9. Si los relojes se desvían más del margen, el lease deja de garantizar un solo coordinador en la vista.
10. No se pueden borrar datasets ni jobs.

## 11. Escenarios para la fase de verificación

Se utiliza la nomenclatura de la biblioteca de escenarios del curso.

| Escenario | Propiedad evaluada en DistriML |
|---|---|
| F0 Referencia | Un job completo sin fallos, para comparar |
| F1, F2 Caída y reinicio | Cada papel por separado y todas las parejas del informe |
| F3, F4 Nodo lento y pérdida de paquetes | Falsos positivos y reintentos |
| F5, F6, F7 Partición y reencuentro | Ambos fragmentos entrenan el mismo job; se conserva un resultado canónico y las huellas coinciden |
| F8, F9 Respuesta perdida y petición duplicada | Un solo job por `client_request_id` |
| F10 Descubrimiento obsoleto | Una IP reasignada a otro nodo |
| F11, F12 Réplica atrasada y escrituras concurrentes | Atraso acotado y reglas de merge |
| F15 Caída del líder | Elección y continuidad del job |
| F16, F17 Sobrecarga y amplificación | Muchos jobs y muchos clientes reintentando |
| F20, F21 Operación no autorizada y repetición | `404` en lo ajeno, y repetir sin efecto |

Se excluyen F13 y F14, al no utilizarse 2PC, y F19, al no existir edición desconectada.
