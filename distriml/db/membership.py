"""Membership persistente y alcanzabilidad local.

Estados persistentes (van al WAL con MEMBERSHIP_CHANGED):  JOINING -> ACTIVE -> LEAVING -> REMOVED.
Estados derivados localmente, que NO se escriben:           ACTIVE <-> FAILED (timeout), FAILED -> CATCHING_UP -> ACTIVE.

    reachable(D) = {D} ∪ { j : j es ACTIVE en el WAL, vimos a j hace ≤ t_fail, j no está CATCHING_UP y la
                          incarnation observada coincide con la de la membership }

La alcanzabilidad es local a cada DB: dos DBs pueden tener `reachable` distintos (partición, conectividad no
transitiva, transición). El sistema no intenta detectar particiones: opera con lo que observa.

Un nodo que vuelve tras estar FAILED pasa a CATCHING_UP y solo vuelve a contar cuando su digest cubre el
`committed_watermark` que esta DB tenía al recibir su primer digest tras el regreso. Un nodo con disco perdido
tiene otra incarnation y no cuenta hasta completar JOINING -> ACTIVE.

La entrada de un nodo nuevo (JoinRequest) la dispara el descubrimiento (`Discovery.on_peer_found`).
"""
from __future__ import annotations

from distriml.common.config import Config
from distriml.db.state import DerivedState


class Reachability:
    def __init__(self, cfg: Config, state: DerivedState, clock=None):
        """`clock`: reloj monótono inyectable (en las pruebas, uno falso)."""
        raise NotImplementedError   # TODO(DB-6)

    def saw(self, node_id: str, incarnation: str) -> None:
        """Se recibió un digest de ese nodo: actualiza last_seen y su estado derivado."""
        raise NotImplementedError   # TODO(DB-6)

    def recompute(self) -> frozenset[str]:
        """Recalcula y devuelve `reachable` (siempre incluye a esta DB). Se llama en cada ronda de sync."""
        raise NotImplementedError   # TODO(DB-6)

    def reachable(self) -> frozenset[str]:
        raise NotImplementedError   # TODO(DB-6)

    def derived_status(self, node_id: str) -> str:
        """ACTIVE | FAILED | CATCHING_UP | JOINING | LEAVING | REMOVED"""
        raise NotImplementedError   # TODO(DB-6)
