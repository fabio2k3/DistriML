# Módulo `discovery`

Responde a una sola pregunta: **¿a qué direcciones puedo hablar?** Lo usan los tres tipos de nodo, así que solo puede
importar `common` (lo vigila `tests/test_architecture.py`).

No decide quién es miembro del cluster (eso lo escribe la DB en su registro) ni quién es alcanzable ahora (eso lo
calcula la DB con el sync). Una dirección descubierta **no** es un par alcanzable hasta que la DB lo confirme.

## Qué va en cada archivo

| Archivo | Contiene | Tarea | Estado |
|---|---|---|---|
| `sources.py` | `DnsSource` y `SeedSource`: fuentes de direcciones candidatas `host:puerto` | WD-2 | por hacer |
| `ip_cache.py` | `IpCache`: `node_id` → direcciones, persistida en disco | WD-2 | por hacer |
| `discovery.py` | `Discovery`: bucle de descubrimiento, Hello, y la API que usan DB y worker | WD-3 (ciclo de vida) y WD-4 (API) | por hacer |

Piezas de otros módulos que se necesitan:

- `common/messages.py`: `Hello`, `HelloReply`, `NodeInfo`, `Role` (**ya hechos**).
- `common/routes.py`: `NODE_HELLO = "/node/hello"` (**ya hecho**).
- `common/transport.py`: `PeerClient` (WD-1), para enviar los Hello.
- `common/config.py`: `dns_name`, `seeds`, `t_disc_ms`, `node_id`, `cluster_id`, `advertise_address`, `data_dir`.

## Qué hay que hacer en cada archivo

### `sources.py` (WD-2)

- `SeedSource(seeds)`: devuelve las semillas tal cual, sin duplicados y en el mismo orden.
- `DnsSource(name, port, resolver=None)`: resuelve el nombre y devuelve `host:puerto` por cada IP. **Si el DNS falla
  devuelve `[]`, no levanta nada**: durante una partición el DNS puede no responder y la ip-cache debe seguir
  funcionando. `resolver` es inyectable para las pruebas (por defecto, `socket.getaddrinfo`).
- Deben poder dar respuestas distintas entre llamadas (un DNS falso que cambia), porque el descubrimiento re-resuelve
  cada `t_disc_ms`.

### `ip_cache.py` (WD-2)

- Guarda como máximo `max_per_node` direcciones por nodo, la más reciente primero.
- `record(node_id, address)` mueve esa dirección al principio.
- `save()` es atómica: fichero temporal, `fsync`, `rename`. Un fallo a mitad de escritura no puede dejar la caché
  corrupta.
- Si el fichero no existe o no se puede leer, **empieza vacía** (es solo una ayuda, no un error).

### `discovery.py` (WD-3 y WD-4)

Algoritmo:

```
al arrancar:    candidatas = ip_cache ∪ DNS(nombre) ∪ semillas
                para cada candidata: Hello; se acepta la respuesta solo si el cluster_id coincide
                si ninguna responde: reintentar cada t_disc_ms con backoff; nunca inventar un cluster
cada t_disc_ms: re-resolver el DNS y añadir direcciones nuevas
al responder:   ip_cache[node_id] = esa dirección (persistida)
si no responde: probar la siguiente de la ip-cache y las del DNS
```

- WD-3: `__init__`, `start()` (hilo de descubrimiento), `stop()`.
- WD-4: `handle_hello` (lado servidor, que cada nodo monta en `/node/hello`), `peers(role)`, `address_of`, `any_db`
  (rota entre las DBs conocidas), `mark_unreachable` y `on_peer_found`.
- La identidad es el `node_id`, no la IP.
- **Tiempo y red inyectables**: al implementar, `Discovery` debe recibir el transporte y el reloj como parámetros
  (con el real por defecto). Hoy `__init__` solo recibe `cfg` y `me`; hay que añadirlos. Nada de llamar directamente a
  `time.sleep()` ni a `httpx`.

## Casos que hay que cubrir (y probar)

| Caso | Comportamiento esperado |
|---|---|
| Primer arranque, sin ip-cache | Se usan DNS y semillas. |
| DNS caído (por ejemplo, durante una partición) | Se usa la ip-cache; no hay excepción. |
| Nadie responde | Reintento con backoff cada `t_disc_ms`; `any_db()` devuelve `None`, no falla. |
| Responde un nodo con otro `cluster_id` | Se descarta y no entra en `peers()`. `handle_hello` responde 409. |
| Un nodo cambia de IP | La nueva dirección se registra en la ip-cache; el `node_id` sigue siendo el mismo. |
| Una IP la reutiliza otro nodo | Se distingue por el `node_id` de la respuesta, no por la IP. |
| Aparece un nodo nuevo | Se llama a los callbacks de `on_peer_found` (la DB lanza entonces su `JoinRequest`). |
| Un nodo vuelve con el disco vacío | Mismo `node_id`, otra `incarnation`: `peers()` lo trata como el mismo nodo. |
| `mark_unreachable(address)` | Se prueba la siguiente candidata; si todas fallan, vuelve a empezar tras el backoff. |

## Cómo se prueba

Pruebas sin red: un DNS falso, un transporte falso y un reloj falso. No hace falta levantar contenedores.
Archivos esperados: `tests/test_discovery_sources.py`, `tests/test_discovery_ip_cache.py`,
`tests/test_discovery.py`.
