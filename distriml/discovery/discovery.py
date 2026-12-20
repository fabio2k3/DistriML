"""Descubrimiento de nodos, común a todos los tipos de nodo.

Responde a una sola pregunta: «¿a qué direcciones puedo hablar?». No decide quién es miembro del cluster
(eso lo escribe la DB en su registro replicado) ni a quién se ve ahora (eso lo calcula el sync). Una dirección
descubierta NO es un par alcanzable hasta que la DB lo confirme.

Fuentes de direcciones candidatas: la ip-cache en disco, la resolución del nombre DNS y las semillas
estáticas. Se complementan: el DNS descubre nodos nuevos y cambios de IP pero puede fallar durante una
partición; la ip-cache sigue funcionando sin DNS pero no descubre nada nuevo; las semillas permiten el
primer arranque.

Algoritmo:
    al arrancar:  candidatas = ip_cache ∪ DNS(nombre) ∪ semillas
                  para cada candidata: Hello; se acepta la respuesta solo si el cluster_id coincide
                  (y, si ya se conoce el node_id esperado, si coincide también)
                  si ninguna responde: reintentar cada t_disc_ms con backoff; nunca se inventa un cluster
    cada t_disc_ms: re-resolver el DNS y añadir direcciones nuevas
    al responder una dirección: ip_cache[node_id] = esa dirección (persistida)
    cuando una dirección deja de responder: probar la siguiente de la ip-cache y las del DNS

La identidad es el node_id, no la IP: un cambio de IP, o una IP reutilizada por otro nodo, no confunde al cluster.

Uso desde cada tipo de nodo:
    DB      `peers(Role.DB)` para saber a qué direcciones mandar sus Digest, y `on_peer_found` para lanzar
            un JoinRequest cuando alguien responde y no figura en la membership.
    worker  `any_db()` para elegir la DB contra la que trabajar (cualquiera vale: ella reenvía al coordinador).
    cliente `any_db()` (o el nombre DNS / una dirección directa, sin usar esta clase).
"""
from __future__ import annotations

from typing import Callable

from distriml.common.config import Config
from distriml.common.messages import Hello, HelloReply, NodeInfo, Role


class Discovery:
    def __init__(self, cfg: Config, me: NodeInfo):
        """`me`: identidad de este nodo (la que se envía en los Hello)."""
        self.cfg = cfg
        self.me = me
        raise NotImplementedError   # TODO(WD-3): ip-cache, fuentes y estado interno

    # ------------------------------------------------------------------ ciclo de vida
    def start(self) -> None:
        """Lanza el hilo de descubrimiento (bucle de arranque y bucle cada t_disc_ms)."""
        raise NotImplementedError   # TODO(WD-3)

    def stop(self) -> None:
        raise NotImplementedError   # TODO(WD-3)

    # ------------------------------------------------------------------ lado servidor (se monta en la API de cada nodo)
    def handle_hello(self, hello: Hello) -> HelloReply:
        """Atiende un saludo: registra al que saluda como candidato y responde con la identidad propia.
        Si el cluster_id no coincide levanta ContractError 409 (cluster distinto)."""
        raise NotImplementedError   # TODO(WD-4)

    # ------------------------------------------------------------------ lado cliente (lo usan DB y worker)
    def peers(self, role: Role | None = None) -> list[NodeInfo]:
        """Nodos que han respondido a un Hello con el cluster_id correcto (filtrables por rol)."""
        raise NotImplementedError   # TODO(WD-4)

    def address_of(self, node_id: str) -> str | None:
        """Última dirección conocida de un nodo, o None."""
        raise NotImplementedError   # TODO(WD-4)

    def any_db(self) -> NodeInfo | None:
        """Una DB a la que hablar, o None si aún no se ha encontrado ninguna.
        Rota entre las conocidas para no cargar siempre la misma."""
        raise NotImplementedError   # TODO(WD-4)

    def mark_unreachable(self, address: str) -> None:
        """Quien llama avisa de que una dirección no respondió: se prueba la siguiente candidata."""
        raise NotImplementedError   # TODO(WD-4)

    def on_peer_found(self, callback: Callable[[NodeInfo], None]) -> None:
        """Registra una función que se llama cada vez que aparece un nodo nuevo o cambia de dirección."""
        raise NotImplementedError   # TODO(WD-4)
